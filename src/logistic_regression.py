from imports import *

class LogisticRegression:
    def __init__ (self, X_train: np.ndarray, y_train: np.ndarray):
        self.X_train = X_train
        self.y_train = y_train
        pass
    #y=XW+b
    def logistic_regression(self, weights: np.ndarray, bias: float) -> tuple[np.ndarray, float]:
        print("yes")
        iter: int = 0
        while iter < 10:
            weights, bias = self.step(weights, bias)
            print(1)
            iter += 1

        acc: float = self.likely_maximum_estimator(self, weights, bias)
        print(acc)
        return weights, bias
    
    def step(self, weights:np.ndarray, bias:float) -> tuple[np.ndarray, float]:
        prod: float = self.likely_maximum_estimator(weights, bias)
        weight_updates = np.zeros_like(weights)
        for i in range(len(weights)):
            w_copy = weights.copy()
            w_copy[i] += 1e-7
            diff = -0.01 * (self.likely_maximum_estimator(w_copy, bias) - prod)
            weight_updates[i] = diff


        bias_diff = bias + 0.0000001
        prod_diff: float = self.likely_maximum_estimator(self, weights, bias_diff)
        bias_update = -0.01 * (prod_diff - prod)


        bias = bias + bias_update
        weights = weights + weight_updates

        return weights, bias
    
    def likely_maximum_estimator(self, weights:np.ndarray, bias:float) -> float:
        log_odds: np.ndarray = self.X_train @ weights + bias
        p: np.ndarray = 1 / (1 + np.exp(-log_odds))
        lme: list = []
        for i in range(len(p)):
            if self.y_train[i] == 0:
                lme.append(p[i])
            elif self.y_train[i] == 1:
                lme.append(1-p[i])
            else:
                raise ValueError(
                    f"self.y.iloc of {i} is wrong: {self.y_train[i]}"
                )
        lmearray: np.ndarray = np.array(lme)
        ans: float = np.prod(lmearray)

        return ans

    
    

