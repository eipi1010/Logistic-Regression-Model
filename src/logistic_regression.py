from imports import *

class LogisticRegression:
    def __init__(self, X_train: np.ndarray, y_train: np.ndarray):
        self.X_train = X_train
        self.y_train = y_train

    def logistic_regression(self, weights: np.ndarray, bias: float, iterations: int = 30) -> float:
        for i in range(iterations):
            weights, bias = self.step(weights, bias)
        return weights, bias
    
    def predict(self, weights: np.ndarray, bias:float, X_test: np.ndarray) -> float:
        z = self.X_train @ weights + bias
        p = 1 / (1+np.exp(-z))
        p = np.clip(p, 1e-10, 1 - 1e-10)
        predictions = (p >= 0.5).astype(int)
        return predictions
    
    def evaluate(self, weights: np.ndarray, bias:float) -> float:
        z = self.X_train @ weights + bias
        p = 1 / (1 + np.exp(-z))
        p = np.clip(p, 1e-10, 1 - 1e-10)
        predictions = (p >= 0.5).astype(int)
        accuracy = np.mean(predictions == self.y_train)
        print(f"The accuracy of the model is: {accuracy}")

        return accuracy


    def step(self, weights: np.ndarray, bias: float, lr: float = 0.01):
        ll = self.log_likelihood(weights, bias)
        weight_updates = np.zeros_like(weights)
        epsilon = 1e-5

        for i in range(len(weights)):
            w_copy = weights.copy()
            w_copy[i] += epsilon
            grad = (self.log_likelihood(w_copy, bias) - ll) / epsilon
            weight_updates[i] = lr * grad

        bias_grad = (self.log_likelihood(weights, bias + epsilon) - ll) / epsilon
        bias += lr * bias_grad
        weights += weight_updates

        return weights, bias

    def log_likelihood(self, weights: np.ndarray, bias: float):
        z = self.X_train @ weights + bias
        p = 1 / (1 + np.exp(-z))
        p = np.clip(p, 1e-10, 1 - 1e-10)
        return np.sum(self.y_train * np.log(p) + (1 - self.y_train) * np.log(1 - p))
