from .generic_mlp import GenericMLP


class MLPRegressor(GenericMLP):
    def predict(self, X):
        return super(MLPRegressor, self).forward(X)[:, 0]


class MultiTargetMLPRegressor(GenericMLP):
    def predict(self, X):
        return super(MultiTargetMLPRegressor, self).forward(X)