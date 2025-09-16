"""Online model implementation - model that participates in training updates"""

from typing import Any, Dict, List, Optional, Tuple, Union
import os

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from safetensors.torch import save_file

from transformers import PreTrainedModel, PreTrainedTokenizer
from trl.trainer.utils import selective_log_softmax

from .base import TrainableModel


class OnlineModel(TrainableModel):
    """Online model class - supports training and DeepSpeed integration"""

    def __init__(
        self,
        name: str,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        device: Optional[Union[str, torch.device]] = None,
        max_new_tokens: int = 512,
        pad_token_id: Optional[int] = None,
        **kwargs: Any,
    ):
        """Initialize online model

        Args:
            name: Model name
            model: Hugging Face model
            tokenizer: Tokenizer
            device: Device
            max_new_tokens: Maximum number of tokens to generate
            pad_token_id: padding token ID
            **kwargs: Other parameters
        """
        super().__init__(name, model, tokenizer, device, **kwargs)

        self.max_new_tokens = max_new_tokens
        self.pad_token_id = (
            pad_token_id or tokenizer.pad_token_id or tokenizer.eos_token_id
        )

        # DeepSpeed related attributes
        self.deepspeed_engine = None
        self.is_deepspeed_enabled = False

        # Set default generation config TODO generation_config 冗余
        self.generation_config.update(
            {
                "max_new_tokens": max_new_tokens,
                "do_sample": True,
                "temperature": 1.0, #TODO 传入temperature
                "top_p": 1.0,#TODO 传入top_p
                "pad_token_id": self.pad_token_id,
            }
        )

    def enable_deepspeed(self, deepspeed_engine: Any) -> None:
        """Enable DeepSpeed engine

        Args:
            deepspeed_engine: DeepSpeed engine instance
        """
        self.deepspeed_engine = deepspeed_engine
        self.is_deepspeed_enabled = True
        self.model = deepspeed_engine.module  # Get the actual model

    def generate_response(
        self,
        conversation_history: List[Dict[str, str]],
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        return_logprobs: bool = True,
        **kwargs: Any,
    ) -> List[Tuple[str, Optional[torch.Tensor]]]:
        """Generate response

        Args:
            conversation_history: Conversation history
            max_length: Maximum length
            temperature: Sampling temperature
            top_p: Top-p parameter
            return_logprobs: Whether to return logprobs
            **kwargs: Other parameters

        Returns:
            List of (Generated text, logprobs tensor or None) tuples
        """
        # Build input text
        input_text = self._format_conversation(conversation_history)

        # Encode input
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(self.device)

        # sampling mode, generate num_responses responses
        num_responses = kwargs.get("num_responses", 1)
        kwargs.pop("num_responses", None)

        # Generation config TODO 修改成self.generation_config
        gen_config = {
            "max_new_tokens": min(self.max_new_tokens, max_length),
            "temperature": temperature,
            "top_p": top_p,
            "do_sample": True,
            "pad_token_id": self.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "return_dict_in_generate": True,
            "output_scores": return_logprobs,
            "num_return_sequences": num_responses,
            **kwargs,
        }

        # Set to evaluation mode for generation
        was_training = self._is_training
        if was_training:
            self.eval()

        try:
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=inputs.input_ids,
                    attention_mask=inputs.attention_mask,
                    **gen_config,
                )

            # Extract generated sequences (may be multiple)
            generated_ids = outputs.sequences
            input_length = inputs.input_ids.shape[1]
            responses = []

            for i in range(generated_ids.shape[0]):
                generated_tokens = generated_ids[i, input_length:]

                # Decode generated text
                generated_text = self.tokenizer.decode(
                    generated_tokens,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True,
                )

                # Compute response logprobs for each sequence if needed
                response_logprobs = None
                if return_logprobs and hasattr(outputs, "scores") and outputs.scores:
                    response_logprobs = self._compute_logprobs(
                        outputs.scores, generated_tokens
                    )
                
                responses.append((generated_text, response_logprobs))

            return responses

        finally:
            # Restore original training state
            if was_training:
                self.train()

    def set_system_prompt(self, system_prompt: str) -> None:
        """Set system prompt for this model.

        Args:
            system_prompt: System prompt content
        """
        self.set_metadata("system_prompt", system_prompt)

    def get_logprobs(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        labels: Optional[torch.Tensor],
        return_completion_masks: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Get label token logprobs for training
        Args:
            input_ids: Input token ids
            attention_mask: Attention mask
            labels: Labels (target sequence for loss calculation)
            return_completion_masks: Whether to return completion masks

        Returns:
            logprobs tensor, or (logprobs, completion_masks) if return_completion_masks=True
        """
        # Forward pass to get logits
        outputs = self.forward(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False
        )

        # Calculate logprobs
        logits = outputs.logits


        shift_logits = logits[..., :-1, :]
        shift_labels = labels[..., 1:]

        valid = (shift_labels != -100) & (
            shift_labels != self.tokenizer.pad_token_id
        )
        safe_labels = shift_labels.masked_fill(~valid, 0).long()

        # 循环计算每个样本的logprobs, 降低峰值显存占用
        token_logprobs = selective_log_softmax(shift_logits, safe_labels)
        token_logprobs = token_logprobs * valid.to(token_logprobs.dtype)
        
        # 逐样本提取 response 段（不等长）
        token_logprobs_response_only_list = [
            token_logprobs[i, valid[i]] for i in range(token_logprobs.size(0))
        ]  # list of [L_i]

        # pad 到同长度
        token_logprobs_response_padding = pad_sequence(
            token_logprobs_response_only_list, batch_first=True, padding_value=0.0
        )  # [B, L_max]

        token_logprobs = token_logprobs_response_padding
        
        if return_completion_masks:
            # 创建对应的 completion_masks
            completion_masks_list = []
            for i in range(valid.size(0)):
                response_mask = valid[i, valid[i]]  # Extract valid positions
                completion_masks_list.append(response_mask)
            
            completion_masks = pad_sequence(
                completion_masks_list, batch_first=True, padding_value=False
            )
            return token_logprobs, completion_masks


        return token_logprobs

    def compute_loss_inputs(# TODO 冗余函数
        self,
        conversation_histories: List[List[Dict[str, str]]],
        responses: List[str],
        max_length: int = 512,
    ) -> Dict[str, torch.Tensor]:
        """Prepare input data for GRPO loss calculation

        Args:
            conversation_histories: List of conversation histories
            responses: List of responses
            max_length: Maximum length

        Returns:
            Dictionary containing input_ids, attention_mask, labels
        """
        batch_input_texts = []
        batch_full_texts = []

        for history, response in zip(conversation_histories, responses):
            input_text = self._format_conversation(history)
            full_text = input_text + response
            batch_input_texts.append(input_text)
            batch_full_texts.append(full_text)

        # Encode input
        self.tokenizer(
            batch_input_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(self.device)

        # Encode full text (including response)
        full_inputs = self.tokenizer(
            batch_full_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(self.device)

        return {
            "input_ids": full_inputs.input_ids,
            "attention_mask": full_inputs.attention_mask,
            "labels": full_inputs.input_ids,  # For calculating logprobs
            "response_start_indices": [
                len(self.tokenizer.encode(text, add_special_tokens=False))
                for text in batch_input_texts
            ],
        }

    def backward(self, loss: torch.Tensor) -> None:
        """Backward pass

        Args:
            loss: Loss tensor
        """
        if self.is_deepspeed_enabled and self.deepspeed_engine:
            self.deepspeed_engine.backward(loss)
        else:
            loss.backward()

    def step(self) -> None:
        """Optimizer step"""
        if self.is_deepspeed_enabled and self.deepspeed_engine:
            self.deepspeed_engine.step()
        else:
            # If not using DeepSpeed, optimizer needs to be handled externally
            raise RuntimeError(
                "DeepSpeed not enabled, optimizer step must be handled externally"
            )

    def _format_conversation(self, conversation_history: List[Dict[str, str]]) -> str:
        """Format conversation history into a single text string.

        Supports optional 'system' role turns by prepending them as context lines
        if tokenizer template is unavailable.
        """
        # Prepend system prompt from metadata if provided
        system_prompt = self.get_metadata("system_prompt")
        if system_prompt:
            history = [{"role": "system", "content": system_prompt}] + list(
                conversation_history
            )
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
                role = turn["role"]
                content = turn["content"]
                if role == "system":
                    formatted_text += f"System: {content}\n"
            # Then user/assistant alternating messages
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

    def compute_response_logprobs(
        self, prompt: str, response: str, max_length: int = 512
    ) -> torch.Tensor:
        """Compute logprobs for a response given prompt using teacher forcing.

        Args:
            prompt: Input prompt text
            response: Response text to compute logprobs for
            max_length: Maximum sequence length

        Returns:
            Response-only logprobs tensor [response_length]
        """
        # Format full sequence
        full_text = prompt + response

        # Tokenize
        full_inputs = self.tokenizer(
            full_text,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=max_length,
        ).to(self.device)

        prompt_inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=max_length,
        ).to(self.device)

        prompt_length = prompt_inputs.input_ids.shape[1]

        # Forward pass
        with torch.no_grad():
            outputs = self.forward(
                input_ids=full_inputs.input_ids,
                attention_mask=full_inputs.attention_mask,
                labels=full_inputs.input_ids,
            )

        # Extract response logprobs
        logits = outputs.logits
        # shift_logits = logits[..., :-1, :].contiguous()
        # shift_labels = full_inputs.input_ids[..., 1:].contiguous()
        shift_logits = logits[..., :-1, :]
        shift_labels = full_inputs.input_ids[..., 1:]

        token_logprobs = F.log_softmax(shift_logits, dim=-1)
        all_logprobs = token_logprobs.gather(
            dim=-1, index=shift_labels.unsqueeze(-1)
        ).squeeze(
            -1
        )  # [1, seq_len-1]

        # Extract only response portion (from prompt_length onward)
        response_logprobs = all_logprobs[0, prompt_length - 1 :]  # Adjust for shift

        return response_logprobs

    def save_model(self, save_path: str) -> None:
        """Save model in safetensors format only

        Args:
            save_path: Save path
        """
        os.makedirs(save_path, exist_ok=True)
        
        if self.is_deepspeed_enabled and self.deepspeed_engine:
            # For DeepSpeed, get the model from engine
            model = self.deepspeed_engine.module
            
            # Save model using save_pretrained with safetensors only
            model.save_pretrained(
                save_path,
                safe_serialization=True  # This ensures only safetensors format
            )
            
        else:
            # For regular PyTorch model
            self.model.save_pretrained(
                save_path,
                safe_serialization=True  # This ensures only safetensors format
            )
        
        # Save tokenizer
        self.tokenizer.save_pretrained(save_path)

    def load_model(self, load_path: str) -> None:
        """Load model

        Args:
            load_path: Load path
        """
        if self.is_deepspeed_enabled and self.deepspeed_engine:
            self.deepspeed_engine.load_checkpoint(load_path)
        else:
            # Directly load state dict
            state_dict = torch.load(
                f"{load_path}/pytorch_model.bin", map_location=self.device
            )
            self.model.load_state_dict(state_dict)
