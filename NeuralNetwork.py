import os
import numpy as np
# import cupy as np
import time



class NeuralNetwork:
    def __init__(self,lambd=0.01):
        self.lambd = lambd  # coefficient  for L2-regulization
        #first layer 784(28x28 image) -> 128
        self.W1 = np.random.randn(128, 784) * np.sqrt(2. / 784)
        self.b1 = np.zeros((128, 1))
        #second layer 128 -> 10
        self.W2 = np.random.randn(10, 128) * np.sqrt(2. / 128)
        self.b2 = np.zeros((10, 1))


    def ReLU(self, x):
        return np.maximum(0, x)

    def softmax(self, x):
        exp_x = np.exp(x - np.max(x, axis=0, keepdims=True))
        return exp_x / np.sum(exp_x, axis=0, keepdims=True)

    def forward(self, X):
        Z1 = self.W1.dot(X) + self.b1
        A1 = self.ReLU(Z1)
        Z2 = self.W2.dot(A1) + self.b2
        A2 = self.softmax(Z2)
        return Z1, A1, Z2, A2

    def one_hot(self, y):
        one_hot_y = np.zeros((y.size, 10))
        one_hot_y[np.arange(y.size), y] = 1
        return one_hot_y.T

    def backward(self, Z1, A1, Z2, A2, X, Y):
        m = Y.size
        one_hot_Y = self.one_hot(Y)

        self.dZ2 = A2 - one_hot_Y

        self.dW2 = (1 / m) * self.dZ2.dot(A1.T) + (self.lambd / m) * self.W2
        self.db2 = 1 / m * np.sum(self.dZ2, axis=1, keepdims=True)

        self.dZ1 = self.W2.T.dot(self.dZ2) * (Z1 > 0)

        self.dW1 = (1 / m) * self.dZ1.dot(X.T) + (self.lambd / m) * self.W1
        self.db1 = 1 / m * np.sum(self.dZ1, axis=1, keepdims=True)
    def update_params(self, alpha):
        self.W1 -= alpha * self.dW1
        self.b1 -= alpha * self.db1
        self.W2 -= alpha * self.dW2
        self.b2 -= alpha * self.db2

    def get_predictions(self, A2):
        return np.argmax(A2, 0)

    def get_accuracy(self, predictions, Y):
        return np.sum(predictions == Y) / Y.size

    def train(self, X, Y, iterations=200, alpha=0.1, batch_size=128):
        m = X.shape[1]
        for i in range(iterations):
            start_time = time.time()
            permutation = np.random.permutation(m)
            X_shuffled = X[:, permutation]
            Y_shuffled = Y[permutation]

            for j in range(0, m, batch_size):
                X_batch = X_shuffled[:, j:j + batch_size]
                Y_batch = Y_shuffled[j:j + batch_size]

                Z1, A1, Z2, A2 = self.forward(X_batch)
                self.backward(Z1, A1, Z2, A2, X_batch, Y_batch)
                self.update_params(alpha)

            if i % 10 == 0:
                _, _, _, A2_full = self.forward(X) #forward only needs X
                preds = self.get_predictions(A2_full)
                acc = self.get_accuracy(preds, Y)
                end_time = time.time() #time end
                epoch_duration = end_time - start_time
                print(f"Accuracy: {acc:.2%} Эпоха {i} выполнена за {epoch_duration:.4f} сек.")

    def test(self, X, Y):
        _, _, _, A2_test = self.forward(X)
        preds = self.get_predictions(A2_test)
        acc = self.get_accuracy(preds, Y)
        print(f"Test Accuracy: {acc:.2%}")
    def predict(self,userInput):
        _, _, _, A2 = self.forward(userInput)
        preds = self.get_predictions(A2)
        return preds
    def save_model(self,fileName: str = "model.npz"):
        np.savez(fileName,
                W1 = self.W1,
                b1 = self.b1,
                W2  = self.W2,
                b2 = self.b2)
    def load(self, fileName: str = "model.npz"):
        if os.path.exists(fileName):
            data = np.load(fileName)
            self.W1 = data['W1']
            self.b1 = data['b1']
            self.W2 = data['W2']
            self.b2 = data['b2']
            print(f"model is loaded {fileName}")
        else:
            print(f"file {fileName} is not found.")
