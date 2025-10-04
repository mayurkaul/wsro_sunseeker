import smbus2
import pigpio
from flask import Flask, render_template
from flask_socketio import SocketIO
import time, csv
from datetime import datetime
import joblib
import numpy as np
import os

# --- Flask setup ---
app = Flask(__name__, template_folder='templates')
app.config['SECRET_KEY'] = 'sunseeker-secret-key'
socketio = SocketIO(app, cors_allowed_origins="*")  # eventlet will be auto-detected

# --- I²C setup ---
bus = smbus2.SMBus(1)
ADDR_RIGHT = 0x23
ADDR_LEFT = 0x5C
ONE_TIME_HIGH_RES_MODE = 0x20

# --- Servo setup ---
SERVO_PIN = 18
pi = pigpio.pi()
if not pi.connected:
    raise RuntimeError("Start pigpio daemon: sudo pigpiod")

def set_servo_angle(angle):
    angle = max(45, min(170, angle))
    pulse = 500 + (angle / 180.0) * 2000
    pi.set_servo_pulsewidth(SERVO_PIN, pulse)
    return angle

def read_lux(addr):
    try:
        data = bus.read_i2c_block_data(addr, ONE_TIME_HIGH_RES_MODE, 2)
        return (data[0] << 8 | data[1]) / 1.2
    except OSError:
        return None

def get_mood(lux_left, lux_right, deadband=10):
    if lux_left is None and lux_right is None:
        return "😴 Sleepy"
    if lux_left is None or lux_right is None:
        return "😉 One eye closed"
    if abs(lux_left - lux_right) < deadband:
        return "😊 Balanced"
    elif lux_left < lux_right:
        return "😎 Looking Right"
    else:
        return "🤔 Looking Left"

# --- Global state ---
training_mode = False
model = None

@app.route('/history_data')
def history_data():
    import pandas as pd
    from flask import jsonify
    try:
        df = pd.read_csv("sunseeker_training_log.csv", header=None)
        df.columns = [
            "timestamp", "luxL_raw", "luxR_raw", "baselineL", "baselineR",
            "luxL", "luxR", "diff", "target", "actual"
        ]
        return jsonify(df.tail(50).to_dict(orient="records"))
    except Exception as e:
        return jsonify([])  # return empty list if error


@app.route('/')
def index():
    return render_template('index.html')

@socketio.on("training_mode")
def handle_training_mode(data):
    global training_mode
    training_mode = data.get("enabled", False)
    print(f"Training mode: {'ON' if training_mode else 'OFF'}")

@socketio.on("retrain_model")
def handle_retrain_model():
    train_model_from_log()

def train_model_from_log():
    import pandas as pd
    from sklearn.linear_model import LinearRegression

    if not os.path.exists("sunseeker_training_log.csv"):
        print("No training log found.")
        return

    df = pd.read_csv("sunseeker_training_log.csv", header=None)
    df.columns = [
        "timestamp", "luxL_raw", "luxR_raw", "baselineL", "baselineR",
        "luxL", "luxR", "diff", "target", "actual"
    ]
    X = df[["luxL", "luxR", "baselineL", "baselineR", "diff"]]
    y = df["target"]
    model = LinearRegression()
    model.fit(X, y)
    joblib.dump(model, "sunseeker_model.pkl")
    print("AI model trained and saved.")

def log_training_data(timestamp, luxL_raw, luxR_raw, baselineL, baselineR, luxL, luxR, diff, target, angle):
    with open("sunseeker_training_log.csv", "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            timestamp,
            luxL_raw, luxR_raw,
            baselineL, baselineR,
            luxL, luxR,
            diff,
            target,
            angle
        ])

def tracker_loop():
    global model

    BASE_ANGLE = 108
    current_angle = BASE_ANGLE
    set_servo_angle(current_angle)

    GAIN = 1 / 20
    DEADBAND = 10
    SMOOTHING = 0.4

    print("Calibrating baseline ambient light...")
    samples = 20
    baseline_left = baseline_right = 0
    for _ in range(samples):
        l = read_lux(ADDR_LEFT) or 0
        r = read_lux(ADDR_RIGHT) or 0
        baseline_left += l
        baseline_right += r
        time.sleep(0.1)
    baseline_left /= samples
    baseline_right /= samples
    print(f"Baseline set: Left={baseline_left:.1f}, Right={baseline_right:.1f}")

    try:
        model = joblib.load("sunseeker_model.pkl")
        print("AI model loaded.")
    except:
        model = None
        print("No model found. Using rule-based logic.")

    while True:
        lux_left_raw = read_lux(ADDR_LEFT)
        lux_right_raw = read_lux(ADDR_RIGHT)
        lux_left = (lux_left_raw or 0) - baseline_left
        lux_right = (lux_right_raw or 0) - baseline_right
        diff = lux_right - lux_left

        if model and not training_mode:
            features = np.array([[lux_left, lux_right, baseline_left, baseline_right, diff]])
            target_angle = model.predict(features)[0]
        else:
            if lux_left_raw is not None and lux_right_raw is not None:
                if abs(diff) > DEADBAND:
                    target_angle = BASE_ANGLE + diff * GAIN
                else:
                    target_angle = BASE_ANGLE
            elif lux_left_raw is not None:
                target_angle = BASE_ANGLE - 20
            elif lux_right_raw is not None:
                target_angle = BASE_ANGLE + 20
            else:
                target_angle = BASE_ANGLE

        target_angle = max(45, min(170, target_angle))

        if abs(target_angle - current_angle) > 1:
            current_angle += SMOOTHING * (target_angle - current_angle)
            current_angle = set_servo_angle(round(current_angle, 1))

        confidence = 1.0 - abs(target_angle - BASE_ANGLE) / (170 - 45)
        confidence = max(0.0, min(1.0, confidence))

        mood = get_mood(lux_left, lux_right, DEADBAND)
        if confidence < 0.3:
            mood += " 🤖 Needs guidance"
        elif confidence > 0.8:
            mood += " 💡 Confident"

        if training_mode:
            log_training_data(
                datetime.now().isoformat(),
                lux_left_raw, lux_right_raw,
                baseline_left, baseline_right,
                lux_left, lux_right,
                diff,
                target_angle,
                current_angle
            )

        socketio.emit('status', {
            'angle': current_angle,
            'luxL': lux_left,
            'luxR': lux_right,
            'mood': mood,
            'diff': diff,
            'target': target_angle,
            'gain': GAIN,
            'baselineL': baseline_left,
            'baselineR': baseline_right,
            'confidence': confidence
        })

        socketio.sleep(0.12)

if __name__ == '__main__':
    socketio.start_background_task(tracker_loop)
    socketio.run(app, host='0.0.0.0', port=5000)
