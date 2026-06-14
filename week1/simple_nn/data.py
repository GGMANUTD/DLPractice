import numpy as np


def load_cifar10_small_split(data_file):
    data = np.load(data_file)
    x_train = data["x_train"].astype(np.float32)
    y_train = data["y_train"].astype(np.int64)
    x_test = data["x_test"].astype(np.float32)
    y_test = data["y_test"].astype(np.int64)
    return x_train, y_train, x_test, y_test
