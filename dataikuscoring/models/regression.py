from .common import PredictionModelMixin
from .model import BaseSingleTargetModel, BaseMultiTargetModel


class RegressionModel(BaseSingleTargetModel, PredictionModelMixin):
    def __repr__(self):
        return "{} Regressor".format(self.algorithm)


class MultiTargetRegressionModel(BaseMultiTargetModel, PredictionModelMixin):
    def __repr__(self):
        return "{} Multi-target Regressor".format(self.algorithm)
