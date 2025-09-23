"""VLLM model implementation - model that uses VLLM for inference only"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch import nn

from .base import ReadOnlyModel, ModelType
from utils.vllm_client import VLLMClient

logger = logging.getLogger(__name__)


class VLLMModel(ReadOnlyModel):
    """VLLM model class - supports inference through VLLM only"""

    def __init__(
        self,
        name: str,
        tokenizer: Any = None,
        vllm_client: Optional[VLLMClient] = None,
        vllm_base_url: Optional[str] = None,
        vllm_host: str = "0.0.0.0",
        vllm_server_port: int = 8000,
        vllm_group_port: int = 51216,
        device: Optional[Union[str, torch.device]] = None,
        max_new_tokens: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        connection_timeout: float = 30.0,
        **kwargs: Any,
    ):
        """Initialize VLLM model

        Args:
            name: Model name
            tokenizer: Tokenizer
            vllm_client: Pre-initialized VLLM client (optional)
            vllm_base_url: Base URL for the vLLM server (used if vllm_client is None)
            vllm_host: IP address of the vLLM server (used if vllm_client is None)
            vllm_server_port: Port number of the vLLM server (used if vllm_client is None)
            vllm_group_port: Port number for the weight update group (used if vllm_client is None)
            device: Device
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            connection_timeout: Timeout duration to wait for server (used if vllm_client is None)
            **kwargs: Other parameters
        """
        super().__init__(name, ModelType.INFERENCE, device, **kwargs)
        
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        
        # Set default generation config
        self.generation_config.update({
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
        })
        
        # Initialize VLLM client
        if vllm_client is not None:
            self.vllm_client = vllm_client
            logger.info(f"Using provided VLLM client for {self.name}")
        else:
            self.vllm_client = VLLMClient(
                base_url=vllm_base_url,
                host=vllm_host,
                server_port=vllm_server_port,
                group_port=vllm_group_port,
                connection_timeout=connection_timeout,
            )
            logger.info(f"VLLM client initialized for {self.name}")

    def set_vllm_client(self, vllm_client: VLLMClient) -> None:
        """Set or replace the VLLM client"""
        self.vllm_client = vllm_client
        logger.info(f"VLLM client set for {self.name}")

    def generate_response(
        self,
        conversation_history: List[Dict[str, str]],
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        return_logprobs: bool = True,
        **kwargs: Any,
    ) -> List[Tuple[str, Optional[torch.Tensor]]]:
        """Generate response using VLLM"""
        if self.vllm_client is None:
            raise RuntimeError("VLLM client not available")

        # Format conversation into prompt
        prompt = self._format_conversation(conversation_history)
        
        # Get generation parameters
        num_responses = kwargs.get("num_responses", 1)
        guided_decoding_regex = kwargs.get("guided_decoding_regex", None)
        generation_kwargs = kwargs.get("generation_kwargs", {})
        
        try:
            # Use VLLMClient's generate method directly
            completion_ids = self.vllm_client.generate(
                prompts=[prompt],
                n=num_responses,
                max_tokens=min(self.max_new_tokens, max_length),
                temperature=temperature,
                top_p=top_p,
                guided_decoding_regex=guided_decoding_regex,
                generation_kwargs=generation_kwargs,
                **{k: v for k, v in kwargs.items() if k not in ["num_responses", "guided_decoding_regex", "generation_kwargs"]},
            )
            
            # Convert token IDs to text using tokenizer
            responses = []
            for completion_id_list in completion_ids:
                if isinstance(completion_id_list, list):
                    generated_text = self.tokenizer.decode(
                        completion_id_list,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=True,
                    )
                else:
                    generated_text = str(completion_id_list)
                
                responses.append((generated_text, None))
            
            return responses[:num_responses]
            
        except Exception as e:
            logger.error(f"VLLM generation failed for {self.name}: {e}")
            return [("", None)] * num_responses

    def update_model_parameters(self, source_model: Optional[nn.Module] = None) -> None:
        """Update VLLM server parameters from source model"""
        if not source_model:
            logger.warning("Source model not available")
            return
        self.vllm_client.update_model_params(source_model)

    def update_named_parameter(self, name: str, weights: torch.Tensor) -> None:
        """Update a specific named parameter in VLLM server"""
        self.vllm_client.update_named_param(name, weights)

    def reset_prefix_cache(self) -> None:
        """Reset the prefix cache for the VLLM server"""
        self.vllm_client.reset_prefix_cache()

    def init_communicator(self, device: Optional[Union[torch.device, str, int]] = None) -> None:
        """Initialize the weight update communicator"""
        self.vllm_client.init_communicator(device=device or self.device)

    def close_communicator(self) -> None:
        """Close the VLLM communicator"""
        self.vllm_client.close_communicator()

    def _format_conversation(self, conversation_history: List[Dict[str, str]]) -> str:
        """Format conversation history into a single text string for VLLM"""
        # Prepend system prompt from metadata if provided
        system_prompt = self.get_metadata("system_prompt")
        if system_prompt:
            history = [{"role": "system", "content": system_prompt}] + list(conversation_history)
        else:
            history = list(conversation_history)

        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                history, tokenize=False, add_generation_prompt=True
            )
        else:
            formatted_text = ""
            # Render system messages first as context
            for turn in history:
                if turn["role"] == "system":
                    formatted_text += f"System: {turn['content']}\n"
            # Then user/assistant alternating messages
            for turn in history:
                if turn["role"] == "user":
                    formatted_text += f"Human: {turn['content']}\n"
                elif turn["role"] == "assistant":
                    formatted_text += f"Assistant: {turn['content']}\n"
            formatted_text += "Assistant: "
            return formatted_text

    def set_system_prompt(self, system_prompt: str) -> None:
        """Set system prompt for this model"""
        self.set_metadata("system_prompt", system_prompt)

    def __del__(self):
        """Cleanup when object is deleted"""
        try:
            self.close_communicator()
        except:
            pass  # Ignore errors during cleanup 