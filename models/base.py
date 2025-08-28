"""Base model classes and interface definitions"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Dict, List, Optional, Protocol, Tuple, Union
import torch
from torch import nn


class ModelType(Enum):
    """Model type enumeration"""
    ONLINE = "online"  # Online model that participates in training updates
    INFERENCE = "inference"  # Inference-only model that doesn't participate in updates
    OPENAI_API = "openai_api"  # Model using OpenAI API


class ModelInterface(Protocol):
    """Model protocol interface - all models should implement this interface"""
    
    @property
    def name(self) -> str:
        """Model name"""
        ...
    
    @property
    def model_type(self) -> ModelType:
        """Model type"""
        ...
    
    def generate_response(
        self,
        conversation_history: List[Dict[str, str]],
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        **kwargs: Any
    ) -> Tuple[str, Optional[torch.Tensor]]:
        """Generate response
        
        Args:
            conversation_history: Conversation history [{"role": str, "content": str}]
            max_length: Maximum generation length
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            **kwargs: Other generation parameters
            
        Returns:
            (Generated text, logprobs tensor or None)
        """
        ...


class BaseModel(ABC):
    """Abstract model base class"""
    
    def __init__(
        self,
        name: str,
        model_type: ModelType,
        device: Optional[Union[str, torch.device]] = None,
        **kwargs: Any
    ):
        """Initialize base model
        
        Args:
            name: Model name
            model_type: Model type
            device: Device
            **kwargs: Other parameters
        """
        self.name = name
        self._model_type = model_type
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.generation_config = {}
        self._metadata = {}
    
    @property
    def model_type(self) -> ModelType:
        """Get model type"""
        return self._model_type
    
    @abstractmethod
    def generate_response(
        self,
        conversation_history: List[Dict[str, str]],
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        **kwargs: Any
    ) -> Tuple[str, Optional[torch.Tensor]]:
        """Generate response - must be implemented by subclasses"""
        pass
    
    def set_generation_config(self, config: Dict[str, Any]) -> None:
        """Set generation configuration"""
        self.generation_config.update(config)
    
    def get_metadata(self, key: str, default: Any = None) -> Any:
        """Get model metadata"""
        return self._metadata.get(key, default)
    
    def set_metadata(self, key: str, value: Any) -> None:
        """Set model metadata"""
        self._metadata[key] = value


class TrainableModel(BaseModel):
    """Trainable model base class - models that participate in training updates"""
    
    def __init__(
        self,
        name: str,
        model: nn.Module,
        tokenizer: Any,
        device: Optional[Union[str, torch.device]] = None,
        **kwargs: Any
    ):
        """Initialize trainable model
        
        Args:
            name: Model name
            model: PyTorch model
            tokenizer: Tokenizer
            device: Device
            **kwargs: Other parameters
        """
        super().__init__(name, ModelType.ONLINE, device, **kwargs)
        self.model = model
        self.tokenizer = tokenizer
        self._is_training = False
        
        # Move model to device
        if hasattr(self.model, 'to'):
            self.model.to(self.device)
    
    def train(self) -> None:
        """Set to training mode"""
        if hasattr(self.model, 'train'):
            self.model.train()
        self._is_training = True
    
    def eval(self) -> None:
        """Set to evaluation mode"""
        if hasattr(self.model, 'eval'):
            self.model.eval()
        self._is_training = False
    
    @property
    def is_training(self) -> bool:
        """Whether in training mode"""
        return self._is_training
    
    def get_logprobs(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Get logprobs for training - subclasses need to implement specific logic"""
        raise NotImplementedError("Subclasses must implement get_logprobs method")
    
    def forward(self, *args, **kwargs) -> Any:
        """Model forward pass - used for training"""
        if hasattr(self.model, 'forward'):
            return self.model(*args, **kwargs)
        else:
            raise NotImplementedError("Model does not implement forward method")
    
    def parameters(self):
        """Get model parameters for optimizer"""
        if hasattr(self.model, 'parameters'):
            return self.model.parameters()
        else:
            return []
    
    def named_parameters(self):
        """Get named parameters"""
        if hasattr(self.model, 'named_parameters'):
            return self.model.named_parameters()
        else:
            return []
    
    def state_dict(self):
        """Get state dictionary"""
        if hasattr(self.model, 'state_dict'):
            return self.model.state_dict()
        else:
            return {}
    
    def load_state_dict(self, state_dict: Dict[str, Any], strict: bool = True) -> None:
        """Load state dictionary"""
        if hasattr(self.model, 'load_state_dict'):
            self.model.load_state_dict(state_dict, strict=strict)


class ReadOnlyModel(BaseModel):
    """Read-only model base class - used only for inference, not training"""
    
    def __init__(
        self,
        name: str,
        model_type: ModelType,
        device: Optional[Union[str, torch.device]] = None,
        **kwargs: Any
    ):
        """Initialize read-only model
        
        Args:
            name: Model name
            model_type: Model type
            device: Device
            **kwargs: Other parameters
        """
        super().__init__(name, model_type, device, **kwargs)
        self._inference_only = True
    
    @property
    def is_inference_only(self) -> bool:
        """Whether this is an inference-only model"""
        return self._inference_only
