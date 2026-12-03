class Classifier:

    def __init__(self, model_parameters):
        """The content of the dss_pipeline_model.gz file"""
        raise NotImplementedError

    def predict_proba(self, X):
        """Predict probability matrix from a 2D numpy array input X"""
        raise NotImplementedError


class Regressor:

    def __init__(self, model_parameters):
        """The content of the dss_pipeline_model.gz file"""
        raise NotImplementedError

    def predict(self, X):
        """Predict target vector (single-target regression) / matrix (multi-target regression) from a 2D numpy array input X"""
        raise NotImplementedError


class Clusterer:

    def __init__(self, model_parameters):
        """The content of the dss_pipeline_model.gz file"""
        raise NotImplementedError

    def predict(self, X):
        """Predict the cluster index for each row of a 2D numpy array input X.

        Anomaly-detection clusterers (e.g. Isolation Forest) additionally expose decision_function(X)
        returning the per-row anomaly score.
        """
        raise NotImplementedError
