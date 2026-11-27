import abc
from typing import Any


class BaseRiskModel(abc.ABC):
    """
    Abstract interface for all ML risk scoring models (XGBoost, LightGBM, Torch, Scikit-Learn).
    Future models implement this interface and register with the model loader.
    """

    @abc.abstractmethod
    def load(self, artifact_path: str) -> None:
        """Loads model weights/artifacts into memory."""
        pass

    @abc.abstractmethod
    def predict_risk(self, feature_dict: dict[str, Any]) -> tuple[float, str, dict[str, Any]]:
        """
        Executes model inference.
        Returns:
            - risk_score: float between 0.0 and 1.0
            - prediction: str ('LEGITIMATE', 'SUSPICIOUS', 'FRAUD')
            - explanation: dict containing feature importances, SHAP values, or risk drivers
        """
        pass


class ModelRegistry:
    """
    In-memory cache for loaded model artifacts to prevent reading from disk on every request.
    """
    _loaded_models: dict[str, BaseRiskModel] = {}

    @classmethod
    def get_model(cls, model_version_id: str) -> BaseRiskModel | None:
        return cls._loaded_models.get(model_version_id)

    @classmethod
    def register_model(cls, model_version_id: str, model_instance: BaseRiskModel) -> None:
        cls._loaded_models[model_version_id] = model_instance

    @classmethod
    def unload_model(cls, model_version_id: str) -> None:
        cls._loaded_models.pop(model_version_id, None)

    @classmethod
    def clear(cls) -> None:
        cls._loaded_models.clear()
