"""Model module - provides different types of model implementations"""

from .base import BaseModel, ModelInterface, ModelType
from .online_model import OnlineModel
from .inference_model import InferenceModel
from .openai_model import OpenAIModel

__all__ = [
    "BaseModel", 
    "ModelInterface", 
    "ModelType",
    "OnlineModel", 
    "InferenceModel", 
    "OpenAIModel"
]
