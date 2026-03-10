
from keras.datasets import mnist
from NeuralNetwork import NeuralNetwork
import numpy as np

def main():
    nn = NeuralNetwork()
    (X_train, Y_train), (X_test, Y_test) = mnist.load_data()
    X_train = np.array(X_train)
    Y_train = np.array(Y_train)
    X_test = np.array(X_test)
    Y_test = np.array(Y_test)
    X_train = X_train.reshape(X_train.shape[0], 784).T/255.

    nn.train(X_train,Y_train,iterations=51)
    X_test = X_test.reshape(X_test.shape[0],784).T / 255.
    nn.test(X_test,Y_test)
    nn.save_model()


def test():
    nn = NeuralNetwork()
    nn.load()
    (X_train, Y_train), (X_test, Y_test) = mnist.load_data()
    X_train = np.array(X_train)
    Y_train = np.array(Y_train)
    X_test = np.array(X_test)
    Y_test = np.array(Y_test)
    X_train = X_train.reshape(X_train.shape[0], 784).T/255.
    X_test = X_test.reshape(X_test.shape[0],784).T / 255.
    nn.test(X_test,Y_test)

if __name__ == "__main__":
    test()
