import numpy as np

from .common import Regressor


class LinearRegressorBase(Regressor):
    def __init__(self, model_parameters):
        self.intercept = model_parameters["intercept"]
        self.coefficients = np.array(model_parameters["coefficients"])

    def predict(self, X):
        return np.dot(np.array(X), self.coefficients.T) + self.intercept

class LinearRegressor(LinearRegressorBase):
    def __repr__(self):
        return "LinearRegressor"

class MultiTargetLinearRegressor(LinearRegressorBase):
    def __repr__(self):
        return "Multi-target LinearRegressor"
