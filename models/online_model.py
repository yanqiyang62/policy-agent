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


import torch
import torch.nn.functional as F

def entropy_from_logits(
    logits: torch.Tensor, chunk_size: int = 128, normalized: bool = False
) -> torch.Tensor:
    """
    若 normalized=True（默认），返回归一化熵 H/log(K)，范围约在 [0, 1]。
    若 normalized=False，返回原始熵（nats）。
    """
    original_shape = logits.shape[:-1]  # all dims except num_classes
    num_classes = logits.shape[-1]

    flat_logits = logits.reshape(-1, num_classes)
    entropies = []
    for chunk in flat_logits.split(chunk_size, dim=0):
        logps = F.log_softmax(chunk, dim=-1)
        chunk_entropy = -(torch.exp(logps) * logps).sum(-1)   # nats
        entropies.append(chunk_entropy)
    entropies = torch.cat(entropies, dim=0)

    if normalized:
        denom = torch.log(torch.tensor(num_classes, dtype=entropies.dtype, device=entropies.device))
        entropies = entropies / denom
        # 可选：把极小数值误差修正到 [0,1] 区间
        entropies = entropies.clamp_(0, 1)

    return entropies.reshape(original_shape)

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
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_forward_batch_size: Optional[int] = None,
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
        self.max_forward_batch_size = max_forward_batch_size

        # DeepSpeed related attributes
        self.deepspeed_engine = None
        self.is_deepspeed_enabled = False

        # Set default generation config
        self.generation_config.update(
            {
                "max_new_tokens": max_new_tokens,
                "do_sample": True,
                "temperature": temperature,
                "top_p": top_p,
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
        enable_thinking: bool = False,
        **kwargs: Any,
    ) -> List[Tuple[str, Optional[torch.Tensor]]]:
        """Generate response

        Args:
            conversation_history: Conversation history
            max_length: Maximum length
            temperature: Sampling temperature
            top_p: Top-p parameter
            return_logprobs: Whether to return logprobs
            enable_thinking: Whether to enable thinking mode in chat template
            **kwargs: Other parameters

        Returns:
            List of (Generated text, logprobs tensor or None) tuples
        """
        # Build input text
        input_text = self._format_conversation(conversation_history, enable_thinking=enable_thinking)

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

        # Update generation config with current parameters
        self.generation_config.update(
            {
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
        )

        # Set to evaluation mode for generation
        was_training = self._is_training
        if was_training:
            self.eval()

        try:
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=inputs.input_ids,
                    attention_mask=inputs.attention_mask,
                    **self.generation_config,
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
        compute_entropy: bool = False,
        max_forward_batch_size: Optional[int] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, List[torch.Tensor]], Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]]:
        """Get label token logprobs for training with memory-efficient batch processing
        Args:
            input_ids: Input token ids
            attention_mask: Attention mask
            labels: Labels (target sequence for loss calculation)
            return_completion_masks: Whether to return completion masks
            compute_entropy: Whether to compute entropy from logits
            max_forward_batch_size: Maximum batch size for forward pass to control memory usage

        Returns:
            - logprobs tensor (if return_completion_masks=False and compute_entropy=False)
            - (logprobs, completion_masks) (if return_completion_masks=True and compute_entropy=False)
            - (logprobs, entropy_list) (if return_completion_masks=False and compute_entropy=True)
                entropy_list is a list of tensors, one per sample, with no padding
            - (logprobs, completion_masks, entropy_list) (if return_completion_masks=True and compute_entropy=True)
                entropy_list is a list of tensors, one per sample, with no padding
        """
        batch_size = input_ids.size(0)
        
        # Set default max_forward_batch_size if not provided
        if max_forward_batch_size is None:
            max_forward_batch_size = self.max_forward_batch_size
            
        if max_forward_batch_size is None:
            # Use a conservative default based on sequence length
            seq_len = input_ids.size(1)
            if seq_len > 8192:
                max_forward_batch_size = 8  # Very long sequences
            elif seq_len > 4096:
                max_forward_batch_size = 16  # Long sequences
            else:
                max_forward_batch_size = 32  # Normal sequences
        
        # If batch is small enough, process normally
        if batch_size <= max_forward_batch_size:
            return self._get_logprobs_single_batch(
                input_ids, attention_mask, labels, return_completion_masks, compute_entropy
            )
        
        # Process in chunks for large batches
        all_token_logprobs = []
        all_completion_masks = [] if return_completion_masks else None
        all_entropies = [] if compute_entropy else None
        
        for start_idx in range(0, batch_size, max_forward_batch_size):
            end_idx = min(start_idx + max_forward_batch_size, batch_size)
            
            # Extract chunk
            chunk_input_ids = input_ids[start_idx:end_idx]
            chunk_attention_mask = attention_mask[start_idx:end_idx] if attention_mask is not None else None
            chunk_labels = labels[start_idx:end_idx] if labels is not None else None
            
            # Process chunk
            result = self._get_logprobs_single_batch(
                chunk_input_ids, chunk_attention_mask, chunk_labels, return_completion_masks, compute_entropy
            )
            
            if return_completion_masks and compute_entropy:
                chunk_logprobs, chunk_masks, chunk_entropy = result
                all_completion_masks.append(chunk_masks)
                # chunk_entropy is a list, extend it
                all_entropies.extend(chunk_entropy)
            elif return_completion_masks:
                chunk_logprobs, chunk_masks = result
                all_completion_masks.append(chunk_masks)
            elif compute_entropy:
                chunk_logprobs, chunk_entropy = result
                # chunk_entropy is a list, extend it
                all_entropies.extend(chunk_entropy)
            else:
                chunk_logprobs = result
            
            all_token_logprobs.append(chunk_logprobs)
        
        # Concatenate results
        token_logprobs = torch.cat(all_token_logprobs, dim=0)
        
        # Return based on flags
        if return_completion_masks and compute_entropy:
            completion_masks = torch.cat(all_completion_masks, dim=0)
            # entropies is already a list (no padding)
            return token_logprobs, completion_masks, all_entropies
        elif return_completion_masks:
            completion_masks = torch.cat(all_completion_masks, dim=0)
            return token_logprobs, completion_masks
        elif compute_entropy:
            # entropies is already a list (no padding)
            return token_logprobs, all_entropies
        else:
            return token_logprobs

    def _get_logprobs_single_batch(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        labels: Optional[torch.Tensor],
        return_completion_masks: bool = False,
        compute_entropy: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, List[torch.Tensor]], Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]]:
        """Process a single batch for logprobs calculation (internal method)"""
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
        
        # Compute entropy if requested
        entropies = None
        if compute_entropy:
            with torch.no_grad():
                # Compute entropy from shift_logits (before masking)
                entropies = entropy_from_logits(shift_logits)
                # Apply valid mask and extract response segments
                entropies = entropies * valid.to(entropies.dtype)
                # Extract response segments (same as logprobs)
                # 只返回归一化的回复的 entropy，不进行 padding
                entropies = [
                    entropies[i, valid[i]] for i in range(entropies.size(0))
                ]  # list of [L_i] tensors, no padding
        
        if return_completion_masks:
            # 创建对应的 completion_masks
            completion_masks_list = []
            for i in range(valid.size(0)):
                response_mask = valid[i, valid[i]]  # Extract valid positions
                completion_masks_list.append(response_mask)
            
            completion_masks = pad_sequence(
                completion_masks_list, batch_first=True, padding_value=False
            )
            
            if compute_entropy:
                return token_logprobs, completion_masks, entropies
            else:
                return token_logprobs, completion_masks
        
        if compute_entropy:
            return token_logprobs, entropies

        return token_logprobs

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

    def _format_conversation(self, conversation_history: List[Dict[str, str]], enable_thinking: bool = False) -> str:
        """Format conversation history into a single text string.

        Args:
            conversation_history: List of conversation turns
            enable_thinking: Whether to enable thinking mode in chat template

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
                history, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
        else:
            raise ValueError("Tokenizer does not support chat template")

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

    def save_model(self, save_path: str) -> None:
        """Save model in bin format only (no checkpoint)

        Args:
            save_path: Save path
        """
        import torch.distributed as dist
        
        # Only save on rank 0 for distributed training
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        
        if rank == 0:
            os.makedirs(save_path, exist_ok=True)
        
        if self.is_deepspeed_enabled and self.deepspeed_engine:
            # For DeepSpeed, get the model from engine
            model = self.deepspeed_engine.module
            
            # Check if ZeRO-3 is enabled
            zero_stage = 0
            try:
                # Try to get zero_stage from DeepSpeed engine config
                if hasattr(self.deepspeed_engine, 'config'):
                    zero_stage = self.deepspeed_engine.config.get('zero_optimization', {}).get('stage', 0)
                elif hasattr(self.deepspeed_engine, 'zero_optimization'):
                    zero_stage = self.deepspeed_engine.zero_optimization.get('stage', 0)
                # Also check if ZeRO-3 is active by checking if parameters are partitioned
                elif hasattr(self.deepspeed_engine, 'zero_optimization_partition_gradients'):
                    # Check if ZeRO-3 partitioning is active
                    if hasattr(model, 'named_parameters'):
                        # Try to access a parameter to see if it's partitioned
                        for name, param in model.named_parameters():
                            if hasattr(param, 'ds_shape') or hasattr(param, 'ds_id'):
                                zero_stage = 3
                                break
            except Exception:
                # If we can't determine zero_stage, assume it's not ZeRO-3
                zero_stage = 0
            
            if zero_stage == 3:
                # For ZeRO-3, need to gather parameters before saving
                # CRITICAL: All ranks must enter GatheredParameters context, not just rank 0!
                # Otherwise, other ranks will hang waiting for gathering operations.
                try:
                    import deepspeed
                    # All ranks enter the context - this is required for ZeRO-3 gathering
                    # Only rank 0 will actually save, but all ranks must participate in gathering
                    with deepspeed.zero.GatheredParameters(list(model.parameters()), modifier_rank=0):
                        # Only rank 0 saves the model
                        if rank == 0:
                            model.save_pretrained(
                                save_path,
                                safe_serialization=False,  # Save as bin format
                                max_shard_size="10GB"  # Shard large models if needed
                            )
                    # Wait for all ranks to exit the context before proceeding
                    if dist.is_available() and dist.is_initialized():
                        dist.barrier()
                except Exception as e:
                    # Fallback: if GatheredParameters fails, try direct save_pretrained
                    # (should work if stage3_gather_16bit_weights_on_model_save is True in config)
                    # Still need to ensure all ranks participate in the save operation
                    if rank == 0:
                        model.save_pretrained(
                            save_path,
                            safe_serialization=False,  # Save as bin format
                            max_shard_size="10GB"  # Shard large models if needed
                        )
                    # All ranks wait for save to complete
                    if dist.is_available() and dist.is_initialized():
                        dist.barrier()
            else:
                # For ZeRO-0/1/2, save normally (but only on rank 0)
                if rank == 0:
                    model.save_pretrained(
                        save_path,
                        safe_serialization=False  # Save as bin format
                    )
                # Wait for rank 0 to finish saving
                if dist.is_available() and dist.is_initialized():
                    dist.barrier()
            
        else:
            # For regular PyTorch model, save on rank 0 only
            if rank == 0:
                self.model.save_pretrained(
                    save_path,
                    safe_serialization=False  # Save as bin format
                )
            # Wait for rank 0 to finish saving
            if dist.is_available() and dist.is_initialized():
                dist.barrier()
        
        # Save tokenizer (only on rank 0)
        if rank == 0:
            self.tokenizer.save_pretrained(save_path)
        
        # Final barrier to ensure all ranks wait for save to complete
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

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
