"""Inference model implementation - inference-only model that doesn't participate in training"""

from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizer, pipeline

from .base import ModelType, ReadOnlyModel


class InferenceModel(ReadOnlyModel):
    """Inference model class - only used for generating responses, doesn't participate in training updates"""

    def __init__(
        self,
        name: str,
        model: Union[PreTrainedModel, str],
        tokenizer: Union[PreTrainedTokenizer, str, None] = None,
        device: Optional[Union[str, torch.device]] = None,
        use_pipeline: bool = False,
        max_new_tokens: int = 512,
        **kwargs: Any,
    ):
        """Initialize inference model

        Args:
            name: Model name
            model: Hugging Face model or model name
            tokenizer: Tokenizer or tokenizer name
            device: Device
            use_pipeline: Whether to use pipeline
            max_new_tokens: Maximum number of tokens to generate
            **kwargs: Other parameters
        """
        super().__init__(name, ModelType.INFERENCE, device, **kwargs)

        self.max_new_tokens = max_new_tokens
        self.use_pipeline = use_pipeline

        if use_pipeline:
            self._init_pipeline(model, tokenizer, **kwargs)
        else:
            self._init_model_tokenizer(model, tokenizer, **kwargs)

    def _init_pipeline(
        self,
        model: Union[PreTrainedModel, str],
        tokenizer: Union[PreTrainedTokenizer, str, None] = None,
        **kwargs: Any,
    ) -> None:
        """Initialize using pipeline

        Args:
            model: Model or model name
            tokenizer: Tokenizer
            **kwargs: Other parameters
        """
        pipeline_kwargs = {
            "model": model,
            "device": 0 if self.device.type == "cuda" else -1,
            "torch_dtype": kwargs.get("torch_dtype", torch.float16),
            "trust_remote_code": kwargs.get("trust_remote_code", True),
        }

        if tokenizer is not None:
            pipeline_kwargs["tokenizer"] = tokenizer

        self.pipe = pipeline("text-generation", **pipeline_kwargs)
        self.model = None
        self.tokenizer = None
        self.pad_token_id = (
            self.pipe.tokenizer.pad_token_id or self.pipe.tokenizer.eos_token_id
        )

    def _init_model_tokenizer(
        self,
        model: Union[PreTrainedModel, str],
        tokenizer: Union[PreTrainedTokenizer, str, None] = None,
        **kwargs: Any,
    ) -> None:
        """Directly initialize model and tokenizer

        Args:
            model: Model or model name
            tokenizer: Tokenizer or tokenizer name
            **kwargs: Other parameters
        """
        if isinstance(model, str):
            # Load from pre-trained model
            from transformers import AutoModel, AutoTokenizer

            self.model = AutoModel.from_pretrained(
                model,
                torch_dtype=kwargs.get("torch_dtype", torch.float16),
                trust_remote_code=kwargs.get("trust_remote_code", True),
                device_map="auto" if self.device.type == "cuda" else None,
            )

            if tokenizer is None:
                tokenizer = model

            self.tokenizer = AutoTokenizer.from_pretrained(
                tokenizer, trust_remote_code=kwargs.get("trust_remote_code", True)
            )
        else:
            self.model = model
            self.tokenizer = tokenizer

        # Ensure model is on correct device
        if hasattr(self.model, "to") and not kwargs.get("device_map"):
            self.model.to(self.device)

        # Set to evaluation mode
        if hasattr(self.model, "eval"):
            self.model.eval()

        self.pipe = None
        self.pad_token_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id

    def generate_response(
        self,
        conversation_history: List[Dict[str, str]],
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        return_logprobs: bool = False,
        **kwargs: Any,
    ) -> Tuple[str, Optional[torch.Tensor]]:
        """Generate response

        Args:
            conversation_history: Conversation history
            max_length: Maximum length
            temperature: Sampling temperature
            top_p: Top-p parameter
            return_logprobs: Whether to return logprobs (inference models usually don't return)
            **kwargs: Other parameters

        Returns:
            (Generated text, None) - Inference models don't return logprobs by default
        """
        if self.use_pipeline:
            return self._generate_with_pipeline(
                conversation_history, max_length, temperature, top_p, **kwargs
            )
        else:
            return self._generate_with_model(
                conversation_history,
                max_length,
                temperature,
                top_p,
                return_logprobs,
                **kwargs,
            )

    def set_system_prompt(self, system_prompt: str) -> None:
        """Set system prompt for this model.

        Args:
            system_prompt: System prompt content
        """
        self.set_metadata("system_prompt", system_prompt)

    def _generate_with_pipeline(
        self,
        conversation_history: List[Dict[str, str]],
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        **kwargs: Any,
    ) -> Tuple[str, Optional[torch.Tensor]]:
        """Generate response using pipeline"""

        # Format conversation history
        input_text = self._format_conversation(conversation_history)

        # Generation config
        gen_config = {
            "max_new_tokens": min(self.max_new_tokens, max_length),
            "temperature": temperature,
            "top_p": top_p,
            "do_sample": True,
            "pad_token_id": self.pad_token_id,
            "eos_token_id": self.pipe.tokenizer.eos_token_id,
            "return_full_text": False,  # Only return generated part
            **kwargs,
        }

        try:
            outputs = self.pipe(input_text, **gen_config)
            generated_text = outputs[0]["generated_text"]
            return generated_text.strip(), None

        except Exception as e:
            print(f"Generation error: {e}")
            return "Sorry, I encountered an error while generating a response.", None

    def _generate_with_model(
        self,
        conversation_history: List[Dict[str, str]],
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        return_logprobs: bool = False,
        **kwargs: Any,
    ) -> Tuple[str, Optional[torch.Tensor]]:
        """Generate response directly using model"""

        # Format conversation history
        input_text = self._format_conversation(conversation_history)

        # Encode input
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(self.device)

        # Generateconfiguration
        gen_config = {
            "max_new_tokens": min(self.max_new_tokens, max_length),
            "temperature": temperature,
            "top_p": top_p,
            "do_sample": True,
            "pad_token_id": self.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "return_dict_in_generate": True,
            "output_scores": return_logprobs,
            **kwargs,
        }

        try:
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=inputs.input_ids,
                    attention_mask=inputs.attention_mask,
                    **gen_config,
                )

            # Extract generated sequence
            generated_ids = outputs.sequences
            input_length = inputs.input_ids.shape[1]
            generated_tokens = generated_ids[0, input_length:]

            # Decode generated text
            generated_text = self.tokenizer.decode(
                generated_tokens,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )

            # Inference models usually don't need logprobs
            logprobs = None
            if return_logprobs and hasattr(outputs, "scores") and outputs.scores:
                logprobs = self._compute_logprobs(outputs.scores, generated_tokens)

            return generated_text.strip(), logprobs

        except Exception as e:
            print(f"Generation error: {e}")
            return "Sorry, I encountered an error while generating a response.", None

    def _format_conversation(self, conversation_history: List[Dict[str, str]]) -> str:
        """Format conversation history to text

        Args:
            conversation_history: Conversation history

        Returns:
            Formatted text
        """
        tokenizer = self.tokenizer if self.tokenizer else self.pipe.tokenizer

        # Prepend system prompt from metadata if provided
        system_prompt = self.get_metadata("system_prompt")
        if system_prompt:
            history = [{"role": "system", "content": system_prompt}] + list(
                conversation_history
            )
        else:
            history = list(conversation_history)

        if hasattr(tokenizer, "apply_chat_template"):
            # Use tokenizer's chat template
            try:
                return tokenizer.apply_chat_template(
                    history, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                # If template fails, use simple formatting
                pass

        # Simple formatting
        formatted_text = ""
        for turn in history:
            role = turn["role"]
            content = turn["content"]
            if role == "user":
                formatted_text += f"Human: {content}\n"
            elif role == "assistant":
                formatted_text += f"Assistant: {content}\n"

        formatted_text += "Assistant: "
        return formatted_text

    def _compute_logprobs(
        self, scores: List[torch.Tensor], generated_tokens: torch.Tensor
    ) -> torch.Tensor:
        """Compute logprobs from generation scores

        Args:
            scores: List of scores during generation
            generated_tokens: Generated token sequence

        Returns:
            Logprobs tensor
        """
        logprobs_list = []

        for i, score in enumerate(scores):
            if i < len(generated_tokens):
                token_logprobs = F.log_softmax(score, dim=-1)
                token_id = generated_tokens[i].item()
                logprob = token_logprobs[0, token_id]
                logprobs_list.append(logprob)

        return torch.stack(logprobs_list) if logprobs_list else torch.tensor([])

    def set_device(self, device: Union[str, torch.device]) -> None:
        """Set device (inference model may need dynamic device switching)

        Args:
            device: Target device
        """
        self.device = torch.device(device) if isinstance(device, str) else device

        if not self.use_pipeline and self.model and hasattr(self.model, "to"):
            self.model.to(self.device)

    def get_model_info(self) -> Dict[str, Any]:
        """Get model info

        Returns:
            Model information dictionary
        """
        info = {
            "name": self.name,
            "type": self.model_type.value,
            "device": str(self.device),
            "use_pipeline": self.use_pipeline,
            "max_new_tokens": self.max_new_tokens,
        }

        if self.use_pipeline and self.pipe:
            info["model_name"] = getattr(self.pipe.model, "_name_or_path", "unknown")
        elif self.model:
            info["model_name"] = getattr(self.model, "_name_or_path", "unknown")

        return info
