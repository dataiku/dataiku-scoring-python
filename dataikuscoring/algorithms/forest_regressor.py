import numpy as np

from .decision_tree_model import DecisionTreeModel
from .common import Regressor

class ForestRegressorBase(Regressor):
    def __init__(self, model_parameters):
        self.trees = [DecisionTreeModel(model_parameters)
                      for model_parameters in model_parameters["trees"]]
        self.feature_converter = self.trees[0].feature_converter

    def _predict(self, data):
        return np.mean([tree._predict(data) for tree in self.trees], axis=0)

    def predict(self, X):
        return [self._predict(data) for data in self.feature_converter(X)]


class ForestRegressor(ForestRegressorBase):
    def __repr__(self):
        return "ForestRegressor(n_trees={})".format(len(self.trees))


class MultiTargetForestRegressor(ForestRegressorBase):
    def __repr__(self):
        return "Multi-target ForestRegressor(n_trees={})".format(len(self.trees))