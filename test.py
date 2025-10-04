def tato(a, b):
    x = square(a) + square(b) #125
    return x-square(a-b) #125-25=100

def square(x):
    return x * x

def switch_example(value):
    match value:
        case 1:
            return "One"
        case 2:
            return "Two"
        case 3:
            return "Three"
        case _:
            return "I dont know"
        
def loop_example():
    for i in range(11):
        print(f"Loop iteration: {i*2}")


        
loop_example()
# print(switch_example(10))