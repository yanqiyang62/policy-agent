#!/usr/bin/env python3
"""
Complete GRPO training script
Integrates rollout, GRPO loss, DeepSpeed, FSDP and different types of models
"""

import argparse
import json
import os
import sys
import traceback
from typing import Any, List, Optional, Tuple
import datetime
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from models import InferenceModel, OnlineModel, OpenAIModel
from models.vllm_model import VLLMModel
from rollouts import BeamSearchRollout, DialogueNode, ScenarioConfigLoader
from rollouts.base import MaxDepthTermination, RuleBasedTermination
from training import GRPOTrainer, setup_deepspeed_config, ConsoleLogger, ProgressiveCurriculumTrainer
from training.trainer_fsdp import GRPOTrainerFSDP
from utils.vllm_client import VLLMClient


def parse_args() -> argparse.Namespace:
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="GRPO training script")

    # Model arguments
    parser.add_argument(
        "--policy_model_name", 
        type=str, 
        required=True, 
        help="Policy model name or path"
    )
    parser.add_argument(
        "--reference_model_name",
        type=str,
        default=None,
        help="Reference model name or path",
    )
    parser.add_argument(
        "--actor_model_type",
        type=str,
        default="same_as_policy",
        choices=["same_as_policy", "inference", "openai"],
        help="Actor model type",
    )
    parser.add_argument(
        "--actor_model_name",
        type=str,
        default=None,
        help="Actor model name (if different from policy)",
    )

    # OpenAI arguments
    parser.add_argument(
        "--openai_api_key", 
        type=str, 
        default=None, 
        help="OpenAI API key"
    )
    parser.add_argument(
        "--openai_model", 
        type=str, 
        default="gpt-3.5-turbo", 
        help="OpenAI model name"
    )
    parser.add_argument(
        "--openai_base_url", 
        type=str, 
        default=None, 
        help="OpenAI API base URL"
    )

    # Training arguments
    parser.add_argument(
        "--num_epochs", 
        type=int, 
        default=3, 
        help="Number of training epochs"
    )
    parser.add_argument(
        "--propagation_gamma",
        type=float,
        default=0.5,
        help="Weight for current node reward when propagating; child-mean weight is (1 - gamma)"
    )
    parser.add_argument(
        "--reward_batch_limit",
        type=int,
        default=80,
        help="Max parallel batch size for computing rewards for nodes"
    )
    parser.add_argument(
        "--batch_size", 
        type=int, 
        default=4, 
        help="Batch size"
    )
    parser.add_argument(
        "--max_forward_batch_size",
        type=int,
        default=None,
        help="Maximum batch size for forward pass to control memory usage (default: auto-detect based on sequence length)"
    )
    parser.add_argument(
        "--learning_rate", 
        type=float, 
        default=1e-5, 
        help="Learning rate"
    )
    parser.add_argument(
        "--max_length", 
        type=int, 
        default=512, 
        help="Maximum sequence length"
    )
    parser.add_argument(
        "--warmup_steps", 
        type=int, 
        default=100, 
        help="Warmup steps"
    )
    parser.add_argument(
        "--kl_coef", 
        type=float, 
        default=0.1, 
        help="KL divergence coefficient"
    )
    parser.add_argument(
        "--clip_coef", 
        type=float, 
        default=0.2, 
        help="PPO clipping coefficient"
    )
    parser.add_argument(
        "--do_evaluation", 
        action="store_true", 
        help="Whether to do evaluation"
    )
    
    # Early stopping arguments
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Maximum number of training steps (if set, overrides num_epochs)"
    )
    parser.add_argument(
        "--early_stopping_patience",
        type=int,
        default=None,
        help="Number of steps with no reward improvement before stopping"
    )
    parser.add_argument(
        "--early_stopping_threshold",
        type=float,
        default=0.01,
        help="Minimum reward improvement to be considered as improvement"
    )
    parser.add_argument(
        "--reward_convergence_window",
        type=int,
        default=5,
        help="Window size for computing reward moving average for convergence check"
    )
    
    # Curriculum learning arguments
    parser.add_argument(
        "--enable_curriculum",
        action="store_true",
        help="Enable progressive curriculum learning"
    )
    parser.add_argument(
        "--max_curriculum_rounds",
        type=int,
        default=5,
        help="Maximum number of curriculum rounds"
    )
    parser.add_argument(
        "--num_turns_per_round",
        type=int,
        default=1,
        help="Number of dialogue turns to train per curriculum round"
    )
    parser.add_argument(
        "--max_steps_per_round",
        type=int,
        default=None,
        help="Maximum training steps per curriculum round"
    )
    parser.add_argument(
        "--min_round_reward",
        type=float,
        default=0.5,
        help="Minimum reward to continue to next curriculum round"
    )
    parser.add_argument(
        "--round_improvement_threshold",
        type=float,
        default=0.01,
        help="Minimum improvement between curriculum rounds"
    )
    parser.add_argument(
        "--round_improvement_window",
        type=int,
        default=3,
        help="Window for checking round-to-round improvement"
    )

    # Rollout arguments
    parser.add_argument(
        "--rollout_type",
        type=str,
        default="beam_search",
        choices=["beam_search"],
        help="Rollout type",
    )
    parser.add_argument(
        "--rollout_sampling", 
        action="store_true", 
        help="Whether to use sampling in rollout"
    )
    parser.add_argument(
        "--num_turns", 
        type=int, 
        default=3, 
        help="Number of dialogue turns per rollout"
    )
    parser.add_argument(
        "--responses_per_turn", 
        type=int, 
        default=2, 
        help="Number of responses per turn"
    )
    parser.add_argument(
        "--group_size",
        type=int,
        default=None,
        help="Number of responses/trajectories per prompt used for GRPO grouping "
             "(defaults to responses_per_turn when not set)",
    )
    parser.add_argument(
        "--global_batch_size",
        type=int,
        default=None,
        help="Total number of responses per optimization step across all ranks. "
             "If not set, defaults to group_size * batch_size * world_size.",
    )
    parser.add_argument(
        "--sample_per_rank_size",
        type=int,
        default=None,
        help="Number of responses assigned to each rank. "
             "If not set, defaults to global_batch_size / world_size.",
    )
    parser.add_argument(
        "--beam_width", 
        type=int, 
        default=3, 
        help="Beam search width"
    )
    parser.add_argument(
        "--max_depth", 
        type=int, 
        default=6, 
        help="Maximum dialogue depth"
    )
    parser.add_argument(
        "--return_logprobs", 
        action="store_true", 
        help="Whether to return logprobs in rollout"
    )
    parser.add_argument(
        "--max_policy_tokens", 
        type=int, 
        default=512, 
        help="Maximum number of tokens for policy model"
    )
    parser.add_argument(
        "--max_actor_tokens", 
        type=int, 
        default=512, 
        help="Maximum number of tokens for actor model"
    )
    parser.add_argument(
        "--enable_thinking",
        action="store_true",
        help="Whether to enable thinking mode in chat template"
    )
    parser.add_argument(
        "--use_async_remote_vllm_rollout",
        action="store_true",
        help="Whether to use async rollout for remote vLLM or OpenAI API (third-party) models"
    )
    parser.add_argument(
        "--rollout_temperature", 
        type=float, 
        default=0.8, 
        help="Temperature for rollout"
    )
    parser.add_argument(
        "--rollout_top_p", 
        type=float, 
        default=0.99, 
        help="Top-p for rollout"
    )
    parser.add_argument(
        "--rollout_use_vllm", 
        action="store_true", 
        help="Whether to use vllm for rollout"
    )
    parser.add_argument(
        "--rollout_vllm_base_url", 
        type=str, 
        default="http://localhost:51216", 
        help="Base URL for vllm"
    )

    # Trainer type selection
    parser.add_argument(
        "--trainer_type",
        type=str,
        default="deepspeed",
        choices=["deepspeed", "fsdp"],
        help="Trainer type: deepspeed or fsdp",
    )

    # DeepSpeed arguments
    parser.add_argument(
        "--use_deepspeed", 
        action="store_true", 
        help="Whether to use DeepSpeed"
    )
    parser.add_argument(
        "--deepspeed_config", 
        type=str, 
        default=None, 
        help="DeepSpeed config file path"
    )
    parser.add_argument(
        "--zero_stage",
        type=int,
        default=2,
        choices=[0, 1, 2, 3],
        help="ZeRO optimization stage",
    )
    parser.add_argument(
        "--fp16", 
        action="store_true", 
        help="Whether to use FP16"
    )
    parser.add_argument(
        "--bf16", 
        action="store_true", 
        help="Whether to use BF16"
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether to use gradient checkpointing",
    )
    parser.add_argument(
        "--offload_optimizer", 
        action="store_true",
        help="Whether to offload optimizer to CPU",
    )
    parser.add_argument(
        "--offload_param",
        action="store_true",
        help="Whether to offload parameters to CPU",
    )
    parser.add_argument(
        "--ds_cpu_offload",
        action="store_true",
        help="Enable CPU offload for both optimizer and parameters (DeepSpeed ZeRO)",
    )
    parser.add_argument(
        "--disable_ds_cpu_offload",
        action="store_true",
        help="Disable DeepSpeed CPU offload for optimizer and parameters (override config)",
    )
    parser.add_argument(
        "--gradient_accumulation_steps", 
        type=int, 
        default=1, 
        help="Gradient accumulation steps"
    )
    parser.add_argument(
        "--use_fp32_loss", 
        action="store_true", 
        help="Whether to use FP32 precision for loss calculation"
    )

    # FSDP arguments
    parser.add_argument(
        "--fsdp_config",
        type=str,
        default=None,
        help="FSDP config file path (JSON format)",
    )
    parser.add_argument(
        "--sharding_strategy",
        type=str,
        default="FULL_SHARD",
        choices=["FULL_SHARD", "SHARD_GRAD_OP", "NO_SHARD"],
        help="FSDP sharding strategy",
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=[None, "fp16", "bf16"],
        help="FSDP mixed precision policy",
    )
    parser.add_argument(
        "--cpu_offload",
        action="store_true",
        help="Whether to offload parameters to CPU in FSDP",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.01,
        help="Weight decay for optimizer",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=str,
        default="linear",
        choices=["linear", "cosine"],
        help="Learning rate scheduler type",
    )

    # Output arguments
    parser.add_argument(
        "--output_dir", 
        type=str, 
        default="./outputs", 
        help="Output directory"
    )
    parser.add_argument(
        "--save_steps", 
        type=int, 
        default=500, 
        help="Save interval"
    )
    parser.add_argument(
        "--logging_steps", 
        type=int, 
        default=10, 
        help="Logging interval"
    )
    parser.add_argument(
        "--eval_steps", 
        type=int, 
        default=500, 
        help="Evaluation interval"
    )
    parser.add_argument(
        "--sample_rollout_step", 
        type=int, 
        default=None, 
        help="Step interval for sampling rollout responses to see current model answers (None to disable)"
    )
    parser.add_argument(
        "--log_type", 
        type=str, 
        default="mlflow", 
        choices=["mlflow", "tensorboard"],
        help="Log type"
    )
    parser.add_argument(
        "--log_dir", 
        type=str, 
        default="./logs", 
        help="Log directory"
    )

    # MLflow / TensorBoard specific arguments
    parser.add_argument(
        "--experiment_name", 
        type=str, 
        default="grpo-training", 
        help="MLflow experiment name"
    )
    parser.add_argument(
        "--run_name", 
        type=str, 
        default=None, 
        help="MLflow run name (optional)"
    )
    parser.add_argument(
        "--log_rollout_history", 
        action="store_true", 
        help="Whether to log rollout conversation history"
    )
    parser.add_argument(
        "--log_reward_details", 
        action="store_true", 
        help="Whether to log detailed reward information"
    )
    parser.add_argument(
        "--tensorboard_log_dir", 
        type=str, 
        default=None, 
        help="TensorBoard log directory (if using TensorBoard)"
    )
    parser.add_argument(
        "--no-compute-entropy",
        dest="compute_entropy",
        action="store_false",
        default=True,
        help="Disable entropy computation and logging (default: enabled)"
    )

    # Reward function
    parser.add_argument(
        "--reward_udf",
        type=str,
        default=None,
        help="Python path to user-defined reward function: module:function",
    )
    parser.add_argument(
        "--reward_model_fn",
        type=str,
        default=None,
        help="Python path to reward model function: module:function",
    )

    # Scenario configuration (JSONL)
    parser.add_argument(
        "--scenarios_jsonl",
        type=str,
        default=None,
        help="Path to JSONL with system prompt, persona, and trigger utterances",
    )
    parser.add_argument(
        "--scenario_filter",
        type=str,
        default=None,
        help="Only load specified scenario_id (optional)",
    )
    parser.add_argument(
        "--training_data_jsonl",
        type=str,
        default=None,
        help="Path to JSONL training data with conversation_history field",
    )
    parser.add_argument(
        "--use_user_system_messages",
        action="store_true",
        default=True,
        help="Use system_messages_user instead of system_messages_assistant",
    )

    # Other arguments
    parser.add_argument(
        "--use_wandb", 
        action="store_true", 
        help="Whether to use Weights & Biases"
    )
    parser.add_argument(
        "--wandb_project", 
        type=str, 
        default="grpo-training", 
        help="W&B project name"
    )
    parser.add_argument(
        "--seed", 
        type=int, 
        default=42, 
        help="Random seed"
    )
    parser.add_argument(
        "--device", 
        type=str, 
        default="auto", 
        help="Device (auto, cuda, cpu)"
    )
    parser.add_argument(
        "--local_rank",
        type=int,
        default=int(os.environ.get("LOCAL_RANK", -1)),
        help="[auto] set by DeepSpeed/torchrun"
    )
    parser.add_argument(
        "--rank", 
        type=int, 
        default=0, 
        help="Process rank for distributed training"
    )
    parser.add_argument(
        "--world_size", 
        type=int, 
        default=1, 
        help="Total number of processes for distributed training"
    )

    args = parser.parse_args()
    
    # Set GPU device for current process
    if args.device == "cuda" and args.local_rank != -1:
        torch.cuda.set_device(args.local_rank)

    # Initialize distributed training (avoid duplicate initialization)
    if torch.distributed.is_available() and not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="nccl")

    # Normalize DeepSpeed CPU offload switches
    # Priority: --disable_ds_cpu_offload > --ds_cpu_offload > individual flags
    if args.disable_ds_cpu_offload:
        args.offload_optimizer = False
        args.offload_param = False
    elif args.ds_cpu_offload:
        args.offload_optimizer = True
        args.offload_param = True
    
    return args


def _import_callable(path: Optional[str]):
    """Import a callable function from a module path."""
    if not path:
        return None
    if ":" not in path:
        raise ValueError("Callable path must be in 'module:function' format")
    
    module_name, func_name = path.split(":", 1)
    import importlib

    mod = importlib.import_module(module_name)
    fn = getattr(mod, func_name, None)
    if fn is None or not callable(fn):
        raise ValueError(
            f"Function '{func_name}' not found or not callable in module '{module_name}'"
        )
    return fn


def setup_device(device: str) -> torch.device:
    """Setup device for training."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        return torch.device(device)


def causal_lm_model_to_fp32_loss(model):
    """ Convert CausalLM model to calculate loss in fp32 """
    import torch

    def causal_lm_forward(
        input_ids=None,
        past_key_values=None,
        attention_mask=None,
        head_mask=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        **deprecated_arguments,
    ):
        kwargs = dict() if model.config.model_type == "llama" else dict(
            head_mask=head_mask)
        output = model.__original_forward__(
            input_ids=input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            labels=None,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **kwargs)

        return_dict = isinstance(output, dict)
        lm_logits = output.logits if return_dict else output[0]
        loss = None
        if labels is not None:
            # move labels to correct device to enable model parallelism
            labels = labels.to(lm_logits.device)
            # Shift so that tokens < n predict n
            shift_logits = lm_logits[..., :-1, :].float().contiguous()
            shift_labels = labels[..., 1:].contiguous()
            batch_size, seq_length, vocab_size = shift_logits.shape
            # Flatten the tokens
            loss_fct = torch.nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(batch_size * seq_length, vocab_size),
                shift_labels.view(batch_size * seq_length))

        if not return_dict:
            # re-pack output with fp32 loss
            return ((loss, ) + output) if loss is not None else output

        output.loss = loss
        return output

    model.__original_forward__ = model.forward
    model.forward = causal_lm_forward


def load_policy_model(
    model_name: str,
    device: torch.device,
    use_fp16: bool = False,
    use_bf16: bool = False,
    max_tokens: int = 512,
    use_fp32_loss: bool = False,
    max_forward_batch_size: Optional[int] = None,
    console_logger: Optional[ConsoleLogger] = None,
) -> Tuple[OnlineModel, Any]:
    """Load policy model and tokenizer."""
    if console_logger:
        console_logger.info(f"Loading policy model: {model_name}")
    else:
        print(f"Loading policy model: {model_name}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    # Set pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model
    model_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16 if use_bf16 else torch.float16 if use_fp16 else torch.float32,
        "use_cache": False,
    }
    
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    # Apply fp32 loss calculation if requested
    if use_fp32_loss:
        causal_lm_model_to_fp32_loss(model)
        if console_logger:
            console_logger.info("Applied FP32 loss calculation to model")
        else:
            print("Applied FP32 loss calculation to model")

    # Create OnlineModel
    online_model = OnlineModel(
        name="policy_model",
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_new_tokens=max_tokens,
        max_forward_batch_size=max_forward_batch_size,
    )

    return online_model, tokenizer


def create_actor_model(
    actor_type: str,
    policy_model: OnlineModel,
    actor_model_name: Optional[str] = None,
    device: torch.device = None,
    openai_api_key: Optional[str] = None,
    openai_model: str = "gpt-3.5-turbo",
    openai_base_url: Optional[str] = None,
    max_tokens: int = 512,
    console_logger: Optional[ConsoleLogger] = None,
    **kwargs,
) -> Any:
    """Create Actor model based on specified type."""
    if actor_type == "same_as_policy":
        return policy_model

    elif actor_type == "inference":
        if not actor_model_name:
            raise ValueError("Must specify actor_model_name when using inference model")

        if console_logger:
            console_logger.info(f"Creating inference Actor model: {actor_model_name}")
        else:
            print(f"Creating inference Actor model: {actor_model_name}")
        
        actor_model = InferenceModel(
            name="actor_inference",
            model=actor_model_name,
            device=device,
            use_pipeline=True,
            **kwargs,
        )
        return actor_model

    elif actor_type == "openai":
        if console_logger:
            console_logger.info(f"Creating OpenAI Actor model: {openai_model}")
        else:
            print(f"Creating OpenAI Actor model: {openai_model}")
        
        api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set, please set OPENAI_API_KEY or --openai_api_key")
        
        actor_model = OpenAIModel(
            name="actor_openai",
            model_name=openai_model,
            api_key=api_key,
            base_url=openai_base_url,
            max_tokens=max_tokens,
            **kwargs,
        )
        return actor_model

    else:
        raise ValueError(f"Unsupported actor model type: {actor_type}")


def create_vllm_model(
    model_name: str,
    tokenizer: Any,
    vllm_client: VLLMClient,
    device: torch.device,
    use_fp16: bool = False,
    use_bf16: bool = False,
    max_tokens: int = 512,
    console_logger: Optional[ConsoleLogger] = None,
) -> VLLMModel:
    """Create VLLM model for rollout."""
    if not vllm_client:
        raise ValueError("vllm_client is required")

    return VLLMModel(
        name="vllm_model",
        tokenizer=tokenizer,
        model=model_name,
        vllm_client=vllm_client,
        device=device,
        use_fp16=use_fp16,
        use_bf16=use_bf16,
        max_tokens=max_tokens,
        console_logger=console_logger,
    )


def create_rollout(
    rollout_type: str,
    policy_model,
    actor_model,
    beam_width: int,
    max_depth: int,
    rollout_sampling: bool = False,
    rollout_temperature: float = 0.8,
    rollout_top_p: float = 0.99,
    use_actor_for_assistant: bool = False,
    **kwargs,
) -> BeamSearchRollout:
    """Create Rollout instance."""
    # Create termination conditions
    max_depth_condition = MaxDepthTermination(max_depth=max_depth)

    # Custom termination condition: Check conversation completion
    def conversation_complete(node: DialogueNode) -> bool:
        message = node.message.lower()
        return any(
            phrase in message
            for phrase in [
                "goodbye",
                "bye",
                "see you",
                "that's all",
                "thank you for your help",
                "no more questions",
                "i'm satisfied",
                "that answers my question",
            ]
        )

    completion_condition = RuleBasedTermination(
        conversation_complete, reason="natural_completion"
    )

    termination_conditions = [max_depth_condition, completion_condition]

    if rollout_type == "beam_search":
        rollout = BeamSearchRollout(
            policy_model=policy_model,
            actor_model=actor_model,
            termination_conditions=termination_conditions,
            beam_width=beam_width,
            generation_config={"temperature": rollout_temperature, "top_p": rollout_top_p},
            rollout_sampling=rollout_sampling,
            use_actor_for_assistant=use_actor_for_assistant,
        )
    else:
        raise ValueError(
            f"Unsupported rollout type: {rollout_type}. Only 'beam_search' is supported."
        )

    return rollout


def create_training_data_from_conversations(args) -> List[DialogueNode]:
    """Create training data from JSONL with conversation_history field.
    
    Expected JSONL format:
    {
        "conversation_history": [
            {"role": "system", "content": "..."},
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "..."},
            ...
        ],
        "system_messages_user": [{"role": "system", "content": "..."}],  # optional
        "metadata": {...}  # optional
    }
    """
    if not args.training_data_jsonl:
        raise ValueError("--training_data_jsonl is required when using conversation data")
    
    root_nodes: List[DialogueNode] = []
    
    with open(args.training_data_jsonl, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            
            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON on line {line_num}: {e}") from e
            
            if "conversation_history" not in data:
                raise ValueError(f"Missing 'conversation_history' field on line {line_num}")
            
            conversation_history = data["conversation_history"]
            if not conversation_history:
                continue
            
            # Build dialogue tree from conversation history
            # Find the last user message as the root
            root = None
            current = None
            
            for msg in conversation_history:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                
                # Skip system messages in tree building
                if role == "system":
                    continue
                
                node = DialogueNode(
                    message=content,
                    role=role,
                    metadata=data.get("metadata", {}).copy() if current is None else {}
                )
                
                if root is None:
                    root = node
                    current = node
                    # Attach system messages to root
                    if args.use_user_system_messages and "system_messages_user" in data:
                        root.metadata["system_messages_user"] = data["system_messages_user"]
                        root.metadata["system_messages_assistant"] = data.get("system_messages_assistant", [])
                    elif "system_messages_assistant" in data:
                        root.metadata["system_messages_assistant"] = data["system_messages_assistant"]
                        root.metadata["system_messages_user"] = data.get("system_messages_user", [])
                else:
                    current.add_child(node)
                    current = node
            
            if root is not None:
                root_nodes.append(root)
    
    if not root_nodes:
        raise ValueError(f"No valid conversation data loaded from {args.training_data_jsonl}")
    
    return root_nodes


def create_training_data(args) -> List[DialogueNode]:
    """Create training data from JSONL scenarios or conversation data."""
    if args.training_data_jsonl and args.scenarios_jsonl:
        raise ValueError("Either --training_data_jsonl or --scenarios_jsonl must be provided")
    
    # Use conversation data if provided
    if args.training_data_jsonl:
        return create_training_data_from_conversations(args)
    
    # Otherwise use scenario-based data
    if not args.scenarios_jsonl and not args.enable_curriculum:
        raise ValueError("Either --training_data_jsonl or --scenarios_jsonl must be provided with enable_curriculum as True")
    
    loader = ScenarioConfigLoader(args.scenarios_jsonl)
    scenarios = loader.all()
    
    if args.scenario_filter:
        scenarios = [s for s in scenarios if s.scenario_id == args.scenario_filter]
    
    if not scenarios:
        raise ValueError(
            "No scenarios loaded. Ensure scenarios_jsonl exists and optional scenario_filter matches."
        )

    root_nodes: List[DialogueNode] = []
    for sc in scenarios:
        if not sc.trigger_utterances:
            raise ValueError(
                f"Scenario '{sc.scenario_id}' must provide at least one trigger_utterances entry."
            )
        
        start_user = sc.trigger_utterances[0]
        dual_msgs = sc.to_dual_persona_system_messages()
        root = DialogueNode(
            message=start_user,
            role="user",
            metadata={
                "scenario_id": sc.scenario_id,
                "scenario_metadata": sc.metadata,
                # Only use split personas for user vs assistant turns
                **dual_msgs,
            },
        )
        root_nodes.append(root)
    
    return root_nodes


def split_data_for_distributed(data: List, world_size: int, rank: int) -> List:
    """Split data across distributed processes ensuring equal steps per rank.

    Drops remainder to keep batch counts synchronized across ranks to avoid NCCL deadlocks with ZeRO-3.
    """
    if world_size <= 1:
        return data
    if not data:
        return data

    # Drop remainder for perfect balance
    chunk_size = len(data) // world_size
    if chunk_size == 0:
        # Not enough samples to split; let every rank process the full data
        return data

    start_idx = rank * chunk_size
    end_idx = start_idx + chunk_size
    return data[start_idx:end_idx]


def setup_output_directory(args: argparse.Namespace) -> str:
    """Setup output directory with timestamp."""
    output_dir = args.output_dir
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(output_dir, f"v_{timestamp}")
    args.output_dir = output_dir
    return output_dir


def setup_models_and_rollout(args: argparse.Namespace, device: torch.device, 
                            console_logger: ConsoleLogger, rank: int) -> Tuple:
    """Setup all models and rollout components."""
    # Load policy model
    policy_model, tokenizer = load_policy_model(
        args.policy_model_name, 
        device, 
        args.fp16, 
        args.bf16, 
        args.max_policy_tokens,
        args.use_fp32_loss,
        args.max_forward_batch_size,
        console_logger,
    )

    # Create reference model (if specified)
    reference_model = None
    if args.reference_model_name:
        console_logger.info(f"Loading reference model: {args.reference_model_name}")
        reference_model, _ = load_policy_model(
            args.reference_model_name, 
            device, 
            args.fp16, 
            args.bf16, 
            args.max_policy_tokens,
            args.use_fp32_loss,
            args.max_forward_batch_size,
            console_logger,
        )
        reference_model.eval()  # Reference model always in evaluation mode

    # Create Actor model
    actor_model = create_actor_model(
        args.actor_model_type,
        policy_model,
        args.actor_model_name,
        device,
        args.openai_api_key,
        args.openai_model,
        args.openai_base_url,
        args.max_actor_tokens,
        console_logger,
    )

    rollout_model = policy_model
    vllm_client = None

    if args.rollout_use_vllm:
        if rank == 0:
            vllm_client = VLLMClient(
                base_url=args.rollout_vllm_base_url,
                connection_timeout=240.0
            )
            vllm_client.init_communicator(device=torch.cuda.current_device())

            rollout_model = create_vllm_model(
                model_name=args.policy_model_name,
                tokenizer=tokenizer,
                vllm_client=vllm_client,
                device=device,
                use_fp16=args.fp16,
                use_bf16=args.bf16,
                max_tokens=args.max_policy_tokens,
                console_logger=console_logger,
            )
        else:
            rollout_model = None

    # Create Rollout
    rollout = None
    if rollout_model is not None:
        rollout = create_rollout(
            args.rollout_type,
            rollout_model,
            actor_model,
            args.beam_width,
            args.max_depth,
            args.rollout_sampling,
        )

    return policy_model, tokenizer, reference_model, actor_model, rollout, vllm_client


def setup_deepspeed_configuration(args: argparse.Namespace) -> Optional[dict]:
    """Setup DeepSpeed configuration."""
    deepspeed_config = None
    if args.use_deepspeed:
        if args.deepspeed_config and os.path.exists(args.deepspeed_config):
            with open(args.deepspeed_config, "r") as f:
                deepspeed_config = json.load(f)
        else:
            deepspeed_config = setup_deepspeed_config(
                train_micro_batch_size_per_gpu=args.batch_size,
                gradient_accumulation_steps=args.gradient_accumulation_steps,
                learning_rate=args.learning_rate,
                warmup_steps=args.warmup_steps,
                fp16_enabled=args.fp16,
                bf16_enabled=args.bf16,
                zero_stage=args.zero_stage,
                offload_optimizer=args.offload_optimizer,
                offload_param=args.offload_param,
                save_config_path=os.path.join(args.output_dir, "deepspeed_config.json"),
            )
        if 'train_micro_batch_size_per_gpu' not in deepspeed_config:
            deepspeed_config['train_micro_batch_size_per_gpu'] = args.batch_size
        return deepspeed_config


def setup_fsdp_configuration(args: argparse.Namespace) -> dict:
    """Setup FSDP configuration."""
    fsdp_config = {}
    
    # Load from file if provided
    if args.fsdp_config and os.path.exists(args.fsdp_config):
        with open(args.fsdp_config, "r") as f:
            fsdp_config = json.load(f)
    else:
        # Create default FSDP config from command line arguments
        from torch.distributed.fsdp import ShardingStrategy
        
        # Map string to ShardingStrategy enum
        sharding_strategy_map = {
            "FULL_SHARD": ShardingStrategy.FULL_SHARD,
            "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
            "NO_SHARD": ShardingStrategy.NO_SHARD,
        }
        
        fsdp_config = {
            "sharding_strategy": sharding_strategy_map.get(args.sharding_strategy, ShardingStrategy.FULL_SHARD),
            "mixed_precision": args.mixed_precision,
            "cpu_offload": args.cpu_offload,
        }
    
    return fsdp_config


def prepare_training_data(args: argparse.Namespace, world_size: int, rank: int, distributed: bool = False) -> Tuple[List[DialogueNode], List[DialogueNode]]:
    """Prepare training and evaluation data for distributed training."""
    # Create training data
    train_root_nodes = create_training_data(args)

    # Split data for evaluation if needed
    if args.do_evaluation:
        if rank == 0:
            # Only rank 0 process performs train/validation data split
            split_idx = int(len(train_root_nodes) * 0.8)
            eval_root_nodes = train_root_nodes[split_idx:]
            train_root_nodes = train_root_nodes[:split_idx]
        else:
            # Other processes use small amount of data as validation set
            eval_root_nodes = train_root_nodes[:min(2, len(train_root_nodes))] if len(train_root_nodes) > 0 else []
    else:
        # If evaluation is not needed, all processes use all data as training data
        eval_root_nodes = []

    if distributed:
    # Distribute data across multiple GPUs
        train_root_nodes = split_data_for_distributed(train_root_nodes, world_size, rank)
        if args.do_evaluation:
            eval_root_nodes = split_data_for_distributed(eval_root_nodes, world_size, rank)

    return train_root_nodes, eval_root_nodes


def create_trainer(args: argparse.Namespace, policy_model, rollout, reward_udf, tokenizer, 
                  reference_model, reward_model_fn, output_dir, rank, world_size, 
                  console_logger, vllm_client):
    """Create the appropriate trainer based on trainer_type."""
    
    if args.trainer_type == "fsdp":
        # Setup FSDP configuration
        fsdp_config = setup_fsdp_configuration(args)
        
        # Create FSDP trainer
        trainer = GRPOTrainerFSDP(
            policy_model=policy_model,
            rollout=rollout,
            reward_function=reward_udf,
            tokenizer=tokenizer,
            reference_model=reference_model,
            reward_model_fn=reward_model_fn,
            fsdp_config=fsdp_config,
            output_dir=output_dir,
            logging_steps=args.logging_steps,
            save_steps=args.save_steps,
            eval_steps=args.eval_steps,
            max_length=args.max_length,
            gradient_checkpointing=args.gradient_checkpointing,
            rank=rank,
            world_size=world_size,
            console_logger=console_logger,
            experiment_name=args.experiment_name,
            run_name=args.run_name,
            log_rollout_history=args.log_rollout_history,
            log_reward_details=args.log_reward_details,
            logger_type=args.log_type,
            tensorboard_log_dir=args.tensorboard_log_dir,
            rollout_use_vllm=args.rollout_use_vllm,
            vllm_client=vllm_client,
            # FSDP-specific parameters
            learning_rate=args.learning_rate,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            lr_scheduler_type=args.lr_scheduler_type,
            propagation_gamma=args.propagation_gamma,
            reward_batch_limit=args.reward_batch_limit,
        )
        
    else:  # deepspeed
        # Setup DeepSpeed configuration
        deepspeed_config = setup_deepspeed_configuration(args)
        
        # Create DeepSpeed trainer
        trainer = GRPOTrainer(
            policy_model=policy_model,
            rollout=rollout,
            reward_function=reward_udf,
            tokenizer=tokenizer,
            reference_model=reference_model,
            reward_model_fn=reward_model_fn,
            deepspeed_config=deepspeed_config,
            output_dir=output_dir,
            logging_steps=args.logging_steps,
            save_steps=args.save_steps,
            eval_steps=args.eval_steps,
            max_length=args.max_length,
            gradient_checkpointing=args.gradient_checkpointing,
            rank=rank,
            world_size=world_size,
            console_logger=console_logger,
            experiment_name=args.experiment_name,
            run_name=args.run_name,
            log_rollout_history=args.log_rollout_history,
            log_reward_details=args.log_reward_details,
            logger_type=args.log_type,
            tensorboard_log_dir=args.tensorboard_log_dir,
            rollout_use_vllm=args.rollout_use_vllm,
            enable_thinking=args.enable_thinking,
            use_async_remote_vllm_rollout=args.use_async_remote_vllm_rollout,
            sample_rollout_step=args.sample_rollout_step,
            compute_entropy=getattr(args, 'compute_entropy', True),  # Default to True if not specified
            vllm_client=vllm_client,
            propagation_gamma=args.propagation_gamma,
            reward_batch_limit=args.reward_batch_limit,
            group_size=args.group_size,
            global_batch_size=args.global_batch_size,
            sample_per_rank_size=args.sample_per_rank_size,
        )
    
    return trainer


def main():
    """Main function for GRPO training."""
    args = parse_args()

    # Setup device
    device = setup_device(args.device)
    
    # Get distributed info
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = args.local_rank
    torch.cuda.set_device(args.local_rank)
    
    # Derive implicit batch parameters when not provided
    effective_group_size = args.group_size or args.responses_per_turn
    if args.global_batch_size is None:
        if args.sample_per_rank_size is not None:
            args.global_batch_size = args.sample_per_rank_size * world_size
        else:
            args.global_batch_size = effective_group_size * args.batch_size * world_size
    if args.sample_per_rank_size is None:
        if args.global_batch_size % max(1, world_size) != 0:
            raise ValueError(
                f"global_batch_size ({args.global_batch_size}) must be divisible by world_size ({world_size}) "
                "when sample_per_rank_size is not provided."
            )
        args.sample_per_rank_size = args.global_batch_size // max(1, world_size)
    
    # Initialize unified console logger
    console_logger = ConsoleLogger("GRPO", rank=rank)
    console_logger.info(f"Using device: {device}")
    console_logger.info(f"Distributed training: world_size={world_size}, rank={rank}")
    console_logger.info(f"Trainer type: {args.trainer_type}")

    # Setup output directory
    output_dir = setup_output_directory(args)

    # Create output directory (only on rank 0)
    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(os.path.join(args.output_dir, "training_args.json"), "w") as f:
            json.dump(vars(args), f, indent=2)
    
    # Setup models and rollout
    policy_model, tokenizer, reference_model, actor_model, rollout, vllm_client = setup_models_and_rollout(
        args, device, console_logger, rank
    )

    # Import UDF and reward model functions if provided
    reward_udf = _import_callable(args.reward_udf)
    reward_model_fn = _import_callable(args.reward_model_fn)

    # Create Trainer with the unified console logger
    trainer = create_trainer(
        args, policy_model, rollout, reward_udf, tokenizer, 
        reference_model, reward_model_fn, args.output_dir, rank, world_size, 
        console_logger, vllm_client
    )

    # Prepare training data
    if rank == 0:
        console_logger.info("Creating training data...")
    
    train_root_nodes, eval_root_nodes = prepare_training_data(args, world_size, rank)

    if rank == 0:
        console_logger.info(f"Training samples: {len(train_root_nodes)}")
        if args.do_evaluation:
            console_logger.info(f"Evaluation samples: {len(eval_root_nodes)}")
        else:
            console_logger.info("Evaluation disabled (do_evaluation=False)")

    # Start training
    if args.enable_curriculum:
        console_logger.info("\nStarting Progressive Curriculum Learning...")
        
        # Create curriculum trainer
        curriculum_trainer = ProgressiveCurriculumTrainer(
            trainer=trainer,
            rollout=rollout,
            output_dir=args.output_dir,
            console_logger=console_logger,
            rank=rank,
        )
        
        try:
            training_results = curriculum_trainer.train_progressive(
                initial_root_nodes=train_root_nodes,
                max_curriculum_rounds=args.max_curriculum_rounds,
                num_turns_per_round=args.num_turns_per_round,
                responses_per_turn=args.responses_per_turn,
                batch_size=args.batch_size,
                kl_coef=args.kl_coef,
                clip_coef=args.clip_coef,
                max_steps_per_round=args.max_steps_per_round,
                early_stopping_patience=args.early_stopping_patience,
                early_stopping_threshold=args.early_stopping_threshold,
                reward_convergence_window=args.reward_convergence_window,
                min_round_reward=args.min_round_reward,
                round_improvement_threshold=args.round_improvement_threshold,
                round_improvement_window=args.round_improvement_window,
                return_logprobs=args.return_logprobs,
                num_epochs=args.num_epochs,
            )
        except Exception as e:
            console_logger.error(f"Curriculum training failed: {e}")
            if vllm_client:
                vllm_client.close_communicator()
            traceback.print_exc()
            sys.exit(1)
    else:
        console_logger.info("\nStarting GRPO training...")

        try:
            training_results = trainer.train(
                train_root_nodes=train_root_nodes,
                num_epochs=args.num_epochs,
                num_turns=args.num_turns,
                responses_per_turn=args.responses_per_turn,
                batch_size=args.batch_size, 
                eval_root_nodes=eval_root_nodes,
                kl_coef=args.kl_coef,
                clip_coef=args.clip_coef,
                do_evaluation=args.do_evaluation,
                return_logprobs=args.return_logprobs,
                max_train_steps=args.max_train_steps,
                early_stopping_patience=args.early_stopping_patience,
                early_stopping_threshold=args.early_stopping_threshold,
                reward_convergence_window=args.reward_convergence_window,
                group_size=args.group_size,
                global_batch_size=args.global_batch_size,
                sample_per_rank_size=args.sample_per_rank_size,
            )
        except Exception as e:
            console_logger.error(f"Training failed: {e}")
            if vllm_client:
                vllm_client.close_communicator()
            traceback.print_exc()
            sys.exit(1)
        finally:
            if vllm_client:
                vllm_client.close_communicator()

    # Save training results (only on rank 0)
    if rank == 0:
        # Normalize best_reward key for curriculum mode
        if 'best_reward' not in training_results:
            curriculum_stats = training_results.get('curriculum_stats', {})
            if isinstance(curriculum_stats, dict):
                training_results['best_reward'] = float(curriculum_stats.get('overall_best_reward', 0.0))
            else:
                training_results['best_reward'] = 0.0
        results_path = os.path.join(args.output_dir, "training_results.json")
        with open(results_path, "w") as f:
            # Convert tensors to serializable format
            serializable_results = {}
            for k, v in training_results.items():
                if isinstance(v, torch.Tensor):
                    serializable_results[k] = v.item()
                else:
                    serializable_results[k] = v
            json.dump(serializable_results, f, indent=2)

        console_logger.info(f"\nTraining completed!")
        if args.enable_curriculum:
            best_rewards = [i['best_reward'] for i in training_results['round_metrics']]
            console_logger.info(f"Last Round Best Reward: {best_rewards[-1]:.4f}")
            console_logger.info(f"Overall Best Reward: {max(best_rewards):.4f}")
        else:
            console_logger.info(f"Best reward: {training_results['best_reward']:.4f}")
        console_logger.info(f"Total training time: {training_results['total_time']:.2f} seconds")
        console_logger.info(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
