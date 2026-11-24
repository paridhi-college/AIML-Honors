# decorators
# to enhance functionality of given function
import time
# app- 1.12.12
# whatsapp- 12.1.0


def profiling(func):
    def wrapper(*args, **kwargs):
        start_time = time.time()

        result = func(*args, **kwargs)

        end_time = time.time()

        print("Total time taken in {}: {} seconds".format(
            func.__name__, end_time - start_time
        ))

        return result

    return wrapper


@profiling
def display_info():
    for i in range(3):
        time.sleep(1)
        print("running display_info")


@profiling
def add(*args):
    time.sleep(2)
    return sum(args)


display_info()
print(add(1, 2, 3, 4, 5))
