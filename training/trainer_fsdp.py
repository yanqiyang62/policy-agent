"""GRPO trainer with FSDP support and pluggable logging backends (MLflow or TensorBoard)"""

import asyncio
import gc
import importlib.util
import json
import math
import os
import random
import shutil
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision
from torch.distributed.fsdp import ShardingStrategy
from torch.distributed.fsdp import StateDictType
from torch.distributed.fsdp import FullStateDictConfig
from torch.distributed.fsdp.api import CPUOffload
from torch.distributed.fsdp.wrap import (
    enable_wrap,
    wrap,
    transformer_auto_wrap_policy,
)
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from losses.grpo import GrpoLoss
from models.base import ModelInterface
from models.online_model import OnlineModel
from rollouts.base import BaseRollout
from rollouts.dialogue_node import DialogueNode
from training.logger import ConsoleLogger

from .data_utils import (
    RolloutDataCollator,
    compute_rewards_from_tree,
    create_training_batch,
    execute_rollout_batch,
    parse_rollout_data,
)

_MLFLOW_AVAILABLE = importlib.util.find_spec("mlflow") is not None

def _rank_is_leader(leadrank: int = 0) -> bool:
    # 单机单进程或未初始化分布式时，视为 leader
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == leadrank
    return True
class RolloutDataset(Dataset):
    """Rollout dataset"""

    def __init__(self, data: List[Dict[str, Any]]):
        self.data = data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.data[idx]


class BaseLogger:
    """Abstract logger interface for training runs."""

    enabled: bool = True

    def log_params(self, params: Dict[str, Any]) -> None:
        pass

    def log_metrics(
        self, metrics: Dict[str, Union[int, float]], step: Optional[int] = None
    ) -> None:
        pass

    def log_artifact(self, path: str, artifact_path: Optional[str] = None) -> None:
        pass

    def log_model(
        self,
        model: Any,
        artifact_path: str,
        registered_model_name: Optional[str] = None,
    ) -> None:
        pass

    def end_run(self) -> None:
        pass


class MLflowLogger(BaseLogger):
    """MLflow-based logger implementation."""

    def __init__(
        self,
        experiment_name: str,
        run_name: Optional[str],
        extra_params: Dict[str, Any],
        console_logger: Optional[ConsoleLogger] = None,
    ):
        self.console_logger = console_logger

        if not _MLFLOW_AVAILABLE:
            if self.console_logger:
                self.console_logger.warning("MLflow is not available. Falling back to no logging.")
            self.enabled = False
            return
        try:
            import mlflow  # type: ignore

            mlflow.set_experiment(experiment_name)
            if run_name is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                run_name = f"grpo_{extra_params.get('model_name', 'model')}_{timestamp}"
            mlflow.start_run(run_name=run_name)
            # store initial params if any
            if extra_params:
                mlflow.log_params(extra_params)
        except Exception as e:
            if self.console_logger:
                self.console_logger.error(f"Failed to setup MLflow: {e}")
                self.console_logger.warning("Continuing without MLflow logging...")
            self.enabled = False
        else:
            self.enabled = True

    def log_params(self, params: Dict[str, Any]) -> None:
        if self.enabled and params:
            import mlflow  # type: ignore

            mlflow.log_params(params)

    def log_metrics(
        self, metrics: Dict[str, Union[int, float]], step: Optional[int] = None
    ) -> None:
        if self.enabled and metrics:
            import mlflow  # type: ignore

            mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, path: str, artifact_path: Optional[str] = None) -> None:
        if self.enabled and os.path.exists(path):
            import mlflow  # type: ignore

            if artifact_path:
                mlflow.log_artifact(path, artifact_path)
            else:
                mlflow.log_artifact(path)

    def log_model(
        self,
        model: Any,
        artifact_path: str,
        registered_model_name: Optional[str] = None,
    ) -> None:
        if not self.enabled:
            return
        try:
            import mlflow.pytorch  # type: ignore

            mlflow.pytorch.log_model(
                model, artifact_path, registered_model_name=registered_model_name
            )
        except Exception as e:
            if self.console_logger:
                self.console_logger.error(f"Failed to log model to MLflow registry: {e}")

    def end_run(self) -> None:
        if self.enabled:
            import mlflow  # type: ignore

            mlflow.end_run()


class TensorBoardLogger(BaseLogger):
    """TensorBoard-based logger implementation using SummaryWriter."""

    def __init__(self, log_dir: str, console_logger: Optional[ConsoleLogger] = None):
        self.console_logger = console_logger

        try:
            os.makedirs(log_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir=log_dir)
            self._hparams_logged = False
        except Exception as e:
            if self.console_logger:
                self.console_logger.error(f"Failed to setup TensorBoard SummaryWriter: {e}")
            self.enabled = False
        else:
            self.enabled = True

    def log_params(self, params: Dict[str, Any]) -> None:
        if not self.enabled or not params:
            return
        # Record params as a text blob once
        if not self._hparams_logged:
            try:
                self.writer.add_text(
                    "hparams",
                    json.dumps(params, ensure_ascii=False, indent=2),
                    global_step=0,
                )
                self._hparams_logged = True
            except Exception:
                pass

    def log_metrics(
        self, metrics: Dict[str, Union[int, float]], step: Optional[int] = None
    ) -> None:
        if not self.enabled or not metrics:
            return
        step_value = 0 if step is None else step
        for key, value in metrics.items():
            try:
                if isinstance(value, (int, float, np.floating)):
                    self.writer.add_scalar(key, float(value), global_step=step_value)
            except Exception:
                continue

    def log_artifact(self, path: str, artifact_path: Optional[str] = None) -> None:
        # TensorBoard does not natively support arbitrary artifacts; best-effort copy to log dir
        if not self.enabled or not os.path.exists(path):
            return
        base_dir = os.path.join(
            self.writer.log_dir, "artifacts" if artifact_path is None else artifact_path
        )
        try:
            os.makedirs(base_dir, exist_ok=True)
            if os.path.isdir(path):
                dest = os.path.join(base_dir, os.path.basename(path))
                if os.path.exists(dest):
                    shutil.rmtree(dest)
                shutil.copytree(path, dest)
            else:
                shutil.copy2(path, base_dir)
        except Exception:
            pass

    def log_model(
        self,
        model: Any,
        artifact_path: str,
        registered_model_name: Optional[str] = None,
    ) -> None:
        # No-op for TensorBoard
        return

    def end_run(self) -> None:
        if self.enabled:
            try:
                self.writer.flush()
                self.writer.close()
            except Exception:
                pass


class GRPOTrainerFSDP:
    """GRPO trainer with FSDP support and pluggable logging (MLflow or TensorBoard)"""

    def __init__(
        self,
        policy_model: OnlineModel,
        rollout: BaseRollout,
        reward_function: Optional[callable],
        tokenizer: Any,
        reference_model: Optional[ModelInterface] = None,
        reward_model_fn: Optional[callable] = None,
        fsdp_config: Optional[Dict[str, Any]] = None,
        output_dir: str = "./outputs",
        logging_steps: int = 10,
        save_steps: int = 500,
        eval_steps: int = 500,
        max_length: int = 512,
        warmup_steps: int = 100,
        weight_decay: float = 0.01,
        lr_scheduler_type: str = "cosine",
        gradient_checkpointing: bool = False,
        grpo_iterations_per_step: int = 1,  # μ parameter from algorithm
        experiment_name: str = "grpo-training",
        run_name: Optional[str] = None,
        log_rollout_history: bool = True,
        log_reward_details: bool = True,
        logger_type: Optional[str] = "mlflow",
        tensorboard_log_dir: Optional[str] = None,
        rank: int = 0,
        world_size: int = 1,
        console_logger: Optional[ConsoleLogger] = None,
        rollout_use_vllm: bool = False,
        learning_rate: float = 5e-5,
        propagation_gamma: float = 0.5,
        reward_batch_limit: int = 80,
        **kwargs: Any,
    ):
        """Initialize GRPO trainer with FSDP support"""
        self.policy_model = policy_model
        self.rollout = rollout
        # Combine user UDF and reward model if provided
        self.user_reward_function = reward_function
        self.reward_model_fn = reward_model_fn
        self.reward_function = self._build_combined_reward_fn()
        self.tokenizer = tokenizer
        self.reference_model = reference_model
        self.output_dir = output_dir
        self.logging_steps = logging_steps
        self.save_steps = save_steps
        self.eval_steps = eval_steps
        self.max_length = max_length
        self.log_rollout_history = log_rollout_history
        self.log_reward_details = log_reward_details
        self.grpo_iterations_per_step = grpo_iterations_per_step
        self.rank = rank
        self.world_size = world_size
        self.rollout_use_vllm = rollout_use_vllm
        self.learning_rate = learning_rate
        self.propagation_gamma = float(propagation_gamma)
        self.reward_batch_limit = int(reward_batch_limit)
        self.warmup_steps = warmup_steps
        self.weight_decay = weight_decay
        self.lr_scheduler_type = lr_scheduler_type
        self.total_training_steps: Optional[int] = None

        # Use provided console logger or create a new one
        if console_logger is not None:
            self.console_logger = console_logger
        else:
            self.console_logger = ConsoleLogger("GRPO-FSDP", rank=rank)

        # Create output directory (only on rank 0)
        if self.rank == 0:
            os.makedirs(output_dir, exist_ok=True)

        # Initialize loss function
        self.grpo_loss = GrpoLoss()

        # Data collator
        self.data_collator = RolloutDataCollator(
            tokenizer=tokenizer, max_length=max_length
        )

        # 强制使用 PyTorch SDPA 注意力，避免 FA2/Triton 依赖
        try:
            if hasattr(self.policy_model, "model") and hasattr(self.policy_model.model, "config"):
                setattr(self.policy_model.model.config, "_attn_implementation", "sdpa")
        except Exception:
            pass

        # FSDP initialization
        self.fsdp_config = fsdp_config or {}
        self.optimizer = None
        self.lr_scheduler = None

        if dist.is_initialized():
            self._initialize_fsdp()
        else:
            self.console_logger.warning("Distributed not initialized, falling back to standard training")
            # Initialize standard optimizer as fallback
            self.optimizer = AdamW(
                self.policy_model.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )
            self._log_optimizer_config(reason="standard_init_fallback")

        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_reward = float("-inf")
        self.training_history = []

        # Rollout history storage
        self.rollout_history = []
        self.reward_history = []

        # Gradient checkpointing（非重入，更稳）
        if gradient_checkpointing and hasattr(policy_model.model, "gradient_checkpointing_enable"):
            try:
                policy_model.model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                # 旧版 transformers 不支持 kwargs，回退到默认启用
                policy_model.model.gradient_checkpointing_enable()

        # Initialize logger (only on rank 0)
        if self.rank == 0:
            self.logger_type = (logger_type or "none").lower()
            if self.logger_type == "mlflow":
                extra = {
                    "model_name": self.policy_model.name,
                    "max_length": self.max_length,
                    "logging_steps": self.logging_steps,
                    "save_steps": self.save_steps,
                    "eval_steps": self.eval_steps,
                    "log_rollout_history": self.log_rollout_history,
                    "log_reward_details": self.log_reward_details,
                    **kwargs,
                }
                self.logger = MLflowLogger(experiment_name, run_name, extra, self.console_logger)
            elif self.logger_type == "tensorboard":
                tb_dir = tensorboard_log_dir or os.path.join(self.output_dir, "tb_logs")
                self.logger = TensorBoardLogger(tb_dir, self.console_logger)
                # Log initial parameters
                self.logger.log_params(
                    {
                        "model_name": self.policy_model.name,
                        "max_length": self.max_length,
                        "logging_steps": self.logging_steps,
                        "save_steps": self.save_steps,
                        "eval_steps": self.eval_steps,
                        "log_rollout_history": self.log_rollout_history,
                        "log_reward_details": self.log_reward_details,
                        **kwargs,
                    }
                )
            else:
                self.logger = BaseLogger()
                self.logger.enabled = False
        else:
            # For non-rank-0 processes, use a dummy logger
            self.logger = BaseLogger()
            self.logger.enabled = False

    def _mlflow_enabled(self) -> bool:
        """Check if MLflow backend is enabled."""
        return isinstance(self.logger, MLflowLogger) and self.logger.enabled

    def _get_current_lr(self) -> float:
        try:
            return float(self.optimizer.param_groups[0].get("lr", 0.0)) if self.optimizer else 0.0
        except Exception:
            return 0.0

    def _log_optimizer_config(self, reason: Optional[str] = None) -> None:
        try:
            if self.rank != 0 or self.optimizer is None:
                return
            header = "Optimizer config"
            if reason:
                header += f" ({reason})"
            self.console_logger.info(header + ":")
            self.console_logger.info(f"  optimizer: AdamW, param_groups={len(self.optimizer.param_groups)}")
            for idx, group in enumerate(self.optimizer.param_groups):
                lr = group.get("lr", None)
                wd = group.get("weight_decay", None)
                betas = group.get("betas", None)
                eps = group.get("eps", None)
                amsgrad = group.get("amsgrad", None)
                num = len(group.get("params", []))
                self.console_logger.info(
                    f"  - group {idx}: lr={lr}, weight_decay={wd}, betas={betas}, eps={eps}, amsgrad={amsgrad}, params={num}"
                )
        except Exception:
            pass

    def _build_combined_reward_fn(self):
        """Combine user-defined reward UDF and reward model outputs by summation."""
        udf = self.user_reward_function
        rmodel = self.reward_model_fn

        if udf is None and rmodel is None:
            return lambda node, history: 0.0

        def _combined(node, history):
            total = 0.0
            if udf is not None:
                try:
                    total += float(udf(node, history))
                except Exception:
                    total += 0.0
            if rmodel is not None:
                try:
                    total += float(rmodel(node, history))
                except Exception:
                    total += 0.0
            return total

        return _combined

    def _initialize_fsdp(self) -> None:
        """Initialize FSDP"""
        try:
            # Get FSDP configuration
            sharding_strategy = self.fsdp_config.get('sharding_strategy', ShardingStrategy.FULL_SHARD)
            mixed_precision_policy = self.fsdp_config.get('mixed_precision', None)
            cpu_offload = False  # 先禁用 offload，减少复杂度

            # Setup mixed precision if specified
            mixed_precision = None
            if mixed_precision_policy:
                if mixed_precision_policy == "fp16":
                    mixed_precision = MixedPrecision(
                        param_dtype=torch.float16,
                        reduce_dtype=torch.float16,
                        buffer_dtype=torch.float16,
                    )
                elif mixed_precision_policy == "bf16":
                    mixed_precision = MixedPrecision(
                        param_dtype=torch.bfloat16,
                        reduce_dtype=torch.bfloat16,
                        buffer_dtype=torch.bfloat16,
                    )

            # CPU offload config
            cpu_offload_config = CPUOffload(offload_params=cpu_offload) if cpu_offload else None
            
            from functools import partial
            # 尝试启用 transformer 自动 wrap；失败则回退 None
            auto_wrap_policy = None
            try:
                block_types = []
                try:
                    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer  # type: ignore
                    block_types.append(Qwen3DecoderLayer)
                except Exception:
                    pass
                try:
                    from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer  # type: ignore
                    block_types.aappenddd(Qwen2DecoderLayer)
                except Exception:
                    pass
                try:
                    from transformers.models.llama.modeling_llama import LlamaDecoderLayer  # type: ignore
                    block_types.append(LlamaDecoderLayer)
                except Exception:
                    pass
                if block_types:
                    auto_wrap_policy = partial(
                        transformer_auto_wrap_policy,
                        transformer_layer_cls=tuple(block_types),
                    )
                    self.console_logger.info(
                        f"Using transformer_auto_wrap_policy with {len(block_types)} layer types"
                    )
                else:
                    self.console_logger.info("No decoder layer types found, using default FSDP wrapping (no auto wrap)")
            except Exception as _e:
                self.console_logger.warning(f"auto_wrap_policy setup failed: {_e}; using default")
                auto_wrap_policy = None
            # Wrap the model
            # 注意：不要对已加载权重使用 to_empty，否则会造成 storage=0
            self.policy_model.model = FSDP(
                self.policy_model.model,
                sharding_strategy=sharding_strategy,
                mixed_precision=mixed_precision,
                cpu_offload=cpu_offload_config,
                auto_wrap_policy=auto_wrap_policy,
                device_id=torch.cuda.current_device(),
                sync_module_states=True,
                use_orig_params=True,
                limit_all_gathers=True,
            )

            # Initialize optimizer
            self.optimizer = AdamW(
                self.policy_model.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )

            # Initialize learning rate scheduler
            def lr_lambda(current_step):
                if current_step < self.warmup_steps:
                    return float(current_step) / float(max(1, self.warmup_steps))
                if self.lr_scheduler_type == "cosine":
                    total = (self.total_training_steps or 10000)
                    progress = float(current_step - self.warmup_steps) / float(
                        max(1, total - self.warmup_steps)
                    )
                    return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
                else:  # linear decay
                    total = (self.total_training_steps or 10000)
                    return max(
                        0.0,
                        1.0
                        - float(current_step - self.warmup_steps)
                        / float(max(1, total - self.warmup_steps)),
                    )

            self.lr_scheduler = LambdaLR(self.optimizer, lr_lambda)
            self._log_optimizer_config(reason="fsdp_init")

            self.console_logger.info(
                f"FSDP initialized with sharding strategy: {sharding_strategy}, "
                f"mixed precision: {mixed_precision_policy}, cpu offload: {cpu_offload}"
            )

        except Exception as e:
            self.console_logger.error(f"Failed to initialize FSDP: {e}")
            self.console_logger.warning("Falling back to standard training...")
            # Initialize standard optimizer as fallback
            self.optimizer = AdamW(
                self.policy_model.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )
            self._log_optimizer_config(reason="fsdp_init_fallback_error")

    def _log_rollout_conversation(
        self,
        root_node: DialogueNode,
        conversation_history: List[List[Dict[str, str]]],
        rewards: List[float],
        step: int,
    ) -> None:
        """Log rollout conversation history to MLflow"""
        if not self.log_rollout_history or not self.logger.enabled or self.rank != 0:
            return

        rollout_data = {
            "step": step,
            "epoch": self.epoch,
            "root_message": root_node.message,
            "root_role": root_node.role,
            "conversations": [],
            "rewards": rewards,
            "timestamp": datetime.now().isoformat(),
        }

        # Process each conversation branch
        for i, (conversation, reward) in enumerate(zip(conversation_history, rewards)):
            conv_data = {"branch_id": i, "reward": reward, "turns": []}

            for turn in conversation:
                conv_data["turns"].append(
                    {"role": turn["role"], "content": turn["content"]}
                )

            rollout_data["conversations"].append(conv_data)

        # Store in memory
        self.rollout_history.append(rollout_data)

        # Log to MLflow as artifact
        rollout_file = os.path.join(self.output_dir, f"rollout_step_{step}.json")
        with open(rollout_file, "w", encoding="utf-8") as f:
            json.dump(rollout_data, f, indent=2, ensure_ascii=False)

        self.logger.log_artifact(rollout_file, f"rollouts/step_{step}")

        # Clean up temporary file only for MLflow backend
        if self._mlflow_enabled():
            os.remove(rollout_file)

    def _log_reward_details(self, batch_data: List[Dict[str, Any]], step: int) -> None:
        """Log detailed reward information"""
        if not self.log_reward_details or not self.logger.enabled or self.rank != 0:
            return

        reward_details = {
            "step": step,
            "epoch": self.epoch,
            "batch_size": len(batch_data),
            "rewards": [],
            "conversation_lengths": [],
            "response_lengths": [],
            "timestamp": datetime.now().isoformat(),
        }

        for item in batch_data:
            reward_details["rewards"].append(item["reward"])

            # Calculate conversation length
            conv_length = len(item["conversation_history"])
            reward_details["conversation_lengths"].append(conv_length)

            # Calculate response length
            response_length = len(item["response"].split())
            reward_details["response_lengths"].append(response_length)

        # Store in memory
        self.reward_history.append(reward_details)

        # Log metrics
        self.logger.log_metrics(
            {
                "reward_mean": (
                    float(np.mean(reward_details["rewards"]))
                    if reward_details["rewards"]
                    else 0.0
                ),
                "reward_std": (
                    float(np.std(reward_details["rewards"]))
                    if reward_details["rewards"]
                    else 0.0
                ),
                "reward_min": (
                    float(np.min(reward_details["rewards"]))
                    if reward_details["rewards"]
                    else 0.0
                ),
                "reward_max": (
                    float(np.max(reward_details["rewards"]))
                    if reward_details["rewards"]
                    else 0.0
                ),
                "conv_length_mean": (
                    float(np.mean(reward_details["conversation_lengths"]))
                    if reward_details["conversation_lengths"]
                    else 0.0
                ),
                "response_length_mean": (
                    float(np.mean(reward_details["response_lengths"]))
                    if reward_details["response_lengths"]
                    else 0.0
                ),
            },
            step=step,
        )

    def _broadcast_dialogue_nodes(self, root_nodes: List[DialogueNode], src_rank: int) -> List[DialogueNode]:
        """Broadcasts DialogueNode objects from src_rank to all ranks."""
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return root_nodes

        # Ensure root_nodes is a list
        if not isinstance(root_nodes, list):
            raise ValueError("root_nodes must be a list.")

        # Use all_gather_object to collect data from all ranks
        gathered_lists = [None for _ in range(torch.distributed.get_world_size())]
        torch.distributed.all_gather_object(gathered_lists, root_nodes)

        # Flatten the gathered lists into a single list
        return [item for lst in gathered_lists for item in lst if lst is not None]

    def _scatter_dialogue_nodes(self, all_processed_nodes: List[DialogueNode], src_rank: int, local_batch_sizes: List[int]) -> List[DialogueNode]:
        """Scatters DialogueNode objects from src_rank to all ranks based on batch sizes."""
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return all_processed_nodes

        world_size = torch.distributed.get_world_size()

        if self.rank == src_rank:
            # Split the processed nodes according to each rank's batch size
            scattered_lists = []
            start_idx = 0
            for i, batch_size in enumerate(local_batch_sizes):
                end_idx = start_idx + batch_size
                scattered_lists.append(all_processed_nodes[start_idx:end_idx])
                start_idx = end_idx
        else:
            scattered_lists = [None for _ in range(world_size)]

        # Scatter the data
        local_nodes = [None]
        torch.distributed.scatter_object_list(local_nodes, scattered_lists, src=src_rank)

        return local_nodes[0] if local_nodes[0] is not None else []

    def train(
        self,
        train_root_nodes: List[DialogueNode],
        num_epochs: int = 3,
        num_turns: int = 3,
        responses_per_turn: int = 2,
        batch_size: int = 4,
        eval_root_nodes: Optional[List[DialogueNode]] = None,
        kl_coef: float = 0.1,
        clip_coef: float = 0.2,
        do_evaluation: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Start training with logging

        Args:
            train_root_nodes: Training root nodes list
            num_epochs: Number of training epochs
            num_turns: Number of dialogue turns per rollout
            responses_per_turn: Number of responses per turn
            batch_size: Batch size
            eval_root_nodes: Evaluation root nodes list
            kl_coef: KL divergence coefficient
            clip_coef: PPO clipping coefficient
            **kwargs: Other parameters

        Returns:
            Training history
        """
        self.console_logger.info("Starting GRPO training with FSDP and logging:")
        self.console_logger.info(f"Training samples: {len(train_root_nodes)}")
        self.console_logger.info(f"Epochs: {num_epochs}")
        self.console_logger.info(f"Dialogue turns: {num_turns}")
        self.console_logger.info(f"Responses per turn: {responses_per_turn}")
        self.console_logger.info(f"Batch size: {batch_size}")
        self.console_logger.info(f"KL coefficient: {kl_coef}")
        self.console_logger.info(f"Clipping coefficient: {clip_coef}")

        # 计算真实的总步数，用于 LR scheduler
        self.total_training_steps = math.ceil(len(train_root_nodes) / max(1, batch_size)) \
            * max(1, num_epochs) * max(1, getattr(self, 'grpo_iterations_per_step', 1))
        if self.lr_scheduler is not None:
            def lr_lambda(current_step):
                if current_step < self.warmup_steps:
                    return float(current_step) / float(max(1, self.warmup_steps))
                if self.lr_scheduler_type == "cosine":
                    total = (self.total_training_steps or 10000)
                    progress = float(current_step - self.warmup_steps) / float(max(1, total - self.warmup_steps))
                    return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
                else:
                    total = (self.total_training_steps or 10000)
                    return max(0.0, 1.0 - float(current_step - self.warmup_steps) / float(max(1, total - self.warmup_steps)))
            self.lr_scheduler = LambdaLR(self.optimizer, lr_lambda)

        start_time = time.time()

        # Log training configuration (only on rank 0)
        if self.logger.enabled and self.rank == 0:
            self.logger.log_params(
                {
                    "num_epochs": num_epochs,
                    "num_turns": num_turns,
                    "responses_per_turn": responses_per_turn,
                    "batch_size": batch_size,
                    "kl_coef": kl_coef,
                    "clip_coef": clip_coef,
                    "train_samples": len(train_root_nodes),
                    "eval_samples": len(eval_root_nodes) if eval_root_nodes else 0,
                }
            )
        if self.rank == 0:
            self.console_logger.info(f"Initial learning rate: {self._get_current_lr():.8f}")

        for epoch in range(num_epochs):
            self.epoch = epoch
            self.console_logger.info(f"\n=== Epoch {epoch + 1}/{num_epochs} ===")

            # Train one epoch
            train_metrics = self._train_epoch(
                train_root_nodes=train_root_nodes,
                num_turns=num_turns,
                responses_per_turn=responses_per_turn,
                batch_size=batch_size,
                kl_coef=kl_coef,
                clip_coef=clip_coef,
                **kwargs,
            )

            # Evaluation (only on rank 0)
            eval_metrics = {}
            if eval_root_nodes and do_evaluation and self.rank == 0:
                eval_metrics = self._evaluate(
                    eval_root_nodes=eval_root_nodes,
                    num_turns=num_turns,
                    responses_per_turn=responses_per_turn,
                    **kwargs,
                )

            # Record training history
            epoch_history = {
                "epoch": epoch + 1,
                "global_step": self.global_step,
                **train_metrics,
                **eval_metrics,
            }
            self.training_history.append(epoch_history)

            # Log to MLflow (only on rank 0)
            if self.logger.enabled and self.rank == 0:
                self.logger.log_metrics(train_metrics, step=self.global_step)
                if eval_metrics:
                    self.logger.log_metrics(eval_metrics, step=self.global_step)

            # Save best model: all ranks must enter FSDP state_dict; only rank 0 writes
            should_save_best = [False]
            if dist.is_available() and dist.is_initialized():
                if self.rank == 0:
                    current_reward = eval_metrics.get(
                        "eval_avg_reward", train_metrics.get("avg_reward", 0)
                    )
                    should_save_best[0] = current_reward > self.best_reward
                dist.broadcast_object_list(should_save_best, src=0)
            else:
                current_reward = eval_metrics.get(
                    "eval_avg_reward", train_metrics.get("avg_reward", 0)
                )
                should_save_best[0] = current_reward > self.best_reward
            if should_save_best[0]:
                if self.rank == 0:
                    self.best_reward = eval_metrics.get(
                        "eval_avg_reward", train_metrics.get("avg_reward", 0)
                    )
                self._save_best_model()
                if self.rank == 0 and self.logger.enabled:
                    self.logger.log_metrics(
                        {"best_reward": float(self.best_reward)}, step=self.global_step
                    )

            # Save model after each epoch: all ranks must enter FSDP state_dict; only rank 0 writes
            self._save_epoch_model(epoch)

        total_time = time.time() - start_time
        self.console_logger.info(f"\nTraining completed! Total time: {total_time:.2f} seconds")

        # Save final model: all ranks must enter FSDP state_dict; only rank 0 writes and logs
        self._save_final_model()

        if self.rank == 0 and self.logger.enabled:
            # Log final artifacts and end logging run
            self._log_final_artifacts()
            self.logger.end_run()

        return {
            "training_history": self.training_history,
            "best_reward": self.best_reward,
            "total_time": total_time,
            "final_metrics": self.training_history[-1] if self.training_history else {},
            "rollout_history": self.rollout_history,
            "reward_history": self.reward_history,
        }

    def _fix_param_name_to_vllm(self, name, extra_prefixes: Optional[list[str]] = None):
        """Fix parameter names for vllm compatibility (remove FSDP prefixes)"""
        extra_prefixes = extra_prefixes or []
        prefixes = ["_fsdp_wrapped_module.", "_checkpoint_wrapped_module."] + extra_prefixes
        for prefix in prefixes:
            name = name.replace(prefix, "")
        return name

    def sync_empty_cache(self):
        """Synchronize and empty CUDA cache across all ranks"""
        if dist.is_initialized():
            dist.barrier()
        torch.cuda.empty_cache()
        if dist.is_initialized():
            dist.barrier()

    def _train_epoch(
        self,
        train_root_nodes: List[DialogueNode],
        num_turns: int,
        responses_per_turn: int,
        batch_size: int,
        kl_coef: float,
        clip_coef: float,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Train one epoch with logging"""

        self.policy_model.train()
        epoch_losses = []
        epoch_rewards = []
        epoch_kl_losses = []
        epoch_policy_losses = []

        # Process training data in batches
        num_batches = (len(train_root_nodes) + batch_size - 1) // batch_size

        random.shuffle(train_root_nodes)
        # clear train_root_nodes children
        for root_node in train_root_nodes:
            root_node.children = []

        if self.rank == 0:
            progress_bar = tqdm(range(num_batches), desc=f"Training Epoch {self.epoch + 1}")
        else:
            progress_bar = range(num_batches)

        for batch_idx in progress_bar:
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(train_root_nodes))
            batch_root_nodes = train_root_nodes[start_idx:end_idx]

            # if rollout_use_vllm, gather all batch_root_nodes to rank 0, do rollout, then scatter results
            if self.rollout_use_vllm:
                leader_rank = 0

                # Gather each rank's local batch_root_nodes to the leader
                combined_root_nodes = batch_root_nodes
                local_batch_sizes = [len(batch_root_nodes)]  # Track batch sizes for each rank

                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    world_size = max(1, self.world_size)
                    gathered_lists = [None for _ in range(world_size)]
                    torch.distributed.all_gather_object(gathered_lists, batch_root_nodes)

                    # Gather batch sizes from all ranks
                    batch_sizes_list = [None for _ in range(world_size)]
                    torch.distributed.all_gather_object(batch_sizes_list, [len(batch_root_nodes)])

                    if self.rank == leader_rank:
                        combined_root_nodes = []
                        local_batch_sizes = []
                        for i, (lst, batch_size_val) in enumerate(zip(gathered_lists, batch_sizes_list)):
                            if lst:
                                combined_root_nodes.extend(lst)

                            local_batch_sizes.append(batch_size_val[0] if batch_size_val and len(batch_size_val) > 0 else 0)
                    else:
                        combined_root_nodes = []
                        local_batch_sizes = []
                else:
                    combined_root_nodes = batch_root_nodes if self.rank == leader_rank else []
                    local_batch_sizes = [len(batch_root_nodes)]

                # Update model parameters to vllm on rank leader_rank
                # Use TRL method for FSDP parameter synchronization
                # self._check_param_full_state_dict(self.policy_model.model)

                self._sync_fsdp1_params_to_vllm(self.policy_model.model, self.rank, leader_rank)

                if self.rank == leader_rank:
                    # Reset vLLM caches more thoroughly
                    self.rollout.policy_model.reset_prefix_cache()
                    self.console_logger.info("FSDP: Updated model parameters to vllm")

                # rollout
                if self.rank == leader_rank:
                    # Execute rollout on all combined root nodes
                    updated_root_nodes = execute_rollout_batch(
                        rollout=self.rollout,
                        root_nodes=combined_root_nodes,
                        num_turns=num_turns,
                        responses_per_turn=responses_per_turn,
                        reward_function=self.reward_function,
                        propagation_gamma=self.propagation_gamma,
                        reward_batch_limit=self.reward_batch_limit,
                        **kwargs,
                    )

                    # Store the processed root nodes for scattering
                    processed_root_nodes = updated_root_nodes
                else:
                    processed_root_nodes = []

                # wait for all ranks to finish rollout
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    torch.distributed.barrier()

                # Scatter processed root nodes from leader to all ranks
                local_updated_root_nodes = self._scatter_dialogue_nodes(
                    processed_root_nodes, src_rank=leader_rank, local_batch_sizes=local_batch_sizes
                )

                # Each rank parses its own rollout data
                batch_data = parse_rollout_data(local_updated_root_nodes, batch_root_nodes)

            else:  # local rollout
                # Execute rollout to generate training data
                batch_data = create_training_batch(
                    rollout=self.rollout,
                    root_nodes=batch_root_nodes,
                    num_turns=num_turns,
                    responses_per_turn=responses_per_turn,
                    reward_function=self.reward_function,
                    propagation_gamma=self.propagation_gamma,
                    reward_batch_limit=self.reward_batch_limit,
                    **kwargs,
                )

            # Check batch_data length
            real_batch_size = len(batch_root_nodes)
            assert len(batch_data) == real_batch_size * responses_per_turn, f"batch_data length: {len(batch_data)}, " \
                               f"expected: {real_batch_size * responses_per_turn}, real_batch_size: {real_batch_size}, responses_per_turn: {responses_per_turn}"
            if not batch_data:
                continue

            # Log rollout history (only on rank 0)
            if batch_idx == 0 and self.rank == 0:  # Log first batch of each epoch
                for i, root_node in enumerate(batch_root_nodes):
                    if i < len(batch_data):
                        # Extract conversation history from batch data
                        conv_histories = []
                        rewards = []
                        for item in batch_data:
                            if item.get("root_node_id") == id(root_node):
                                conv_histories.append(item["conversation_history"])
                                rewards.append(item["reward"])

                        if conv_histories:
                            self._log_rollout_conversation(
                                root_node, conv_histories, rewards, self.global_step
                            )

            # Log reward details (only on rank 0)
            if self.rank == 0:
                self._log_reward_details(batch_data, self.global_step)

            # Calculate rewards
            rewards = [item["reward"] for item in batch_data]
            epoch_rewards.extend(rewards)
            self.console_logger.debug(f"mean reward: {np.mean(rewards)}")

            # Prepare training batch
            training_batch = self.data_collator(batch_data)

            # Move to GPU
            for key in training_batch:
                if isinstance(training_batch[key], torch.Tensor):
                    training_batch[key] = training_batch[key].to(
                        self.policy_model.device
                    )

            # Compute old logprobs for each response
            old_logprobs = None
            completion_masks = None
            with torch.no_grad():
                old_logprobs, completion_masks = self.policy_model.get_logprobs(
                    input_ids=training_batch["input_ids"],
                    attention_mask=training_batch["attention_mask"],
                    labels=training_batch["labels"],
                    return_completion_masks=True,
                )

            # Calculate reference logprobs (if reference model provided)
            ref_logprobs = None
            if self.reference_model and kl_coef > 0:
                with torch.no_grad():
                    ref_logprobs = self.reference_model.get_logprobs(
                        input_ids=training_batch["input_ids"],
                        attention_mask=training_batch["attention_mask"],
                        labels=training_batch["labels"],
                    )

            # GRPO iteration loop (step 10: for GRPO iteration = 1, ..., μ do)
            grpo_iterations = getattr(self, 'grpo_iterations_per_step', 1)

            for grpo_iter in range(grpo_iterations):
                # Zero gradients
                self.optimizer.zero_grad()

                current_logprobs = self.policy_model.get_logprobs(
                    input_ids=training_batch["input_ids"],
                    attention_mask=training_batch["attention_mask"],
                    labels=training_batch["labels"],
                )

                # Calculate GRPO loss (step 11: Update policy model by maximizing GRPO objective)
                loss_outputs = self.grpo_loss(
                    logprobs=current_logprobs,
                    old_logprobs=old_logprobs,
                    rewards=training_batch["rewards"],
                    group_ids=training_batch["group_ids"],
                    ref_logprobs=ref_logprobs,
                    completion_masks=completion_masks,
                    kl_coef=kl_coef,
                    clip_coef=clip_coef,
                )

                loss = loss_outputs["loss"]
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

                # Backward pass
                loss.backward()

                # Gradient clipping
                # torch.nn.utils.clip_grad_norm_(self.policy_model.model.parameters(), 1.0)

                # Update parameters
                self.optimizer.step()
                if self.lr_scheduler:
                    self.lr_scheduler.step()

                torch.cuda.synchronize()
                print("step peak MB:", torch.cuda.max_memory_allocated() / 1024 ** 2)

            # Record metrics
            epoch_losses.append(loss.item())
            epoch_policy_losses.append(loss_outputs["policy_loss"].item())
            epoch_kl_losses.append(loss_outputs["kl_loss"].item())

            self.global_step += 1

            # Update progress bar (only on rank 0)
            if self.rank == 0 and hasattr(progress_bar, 'set_postfix'):
                progress_bar.set_postfix(
                    {
                        "loss": f"{loss.item():.4f}",
                        "reward": f"{np.mean(rewards):.3f}",
                        "kl": f"{loss_outputs['kl_loss'].item():.4f}",
                    }
                )

            # Log training step (only on rank 0)
            if self.global_step % self.logging_steps == 0 and self.rank == 0:
                self._log_training_step(loss_outputs, rewards)

            # Save checkpoint every save_steps (only on rank 0)
            if self.global_step % self.save_steps == 0 and self.rank == 0:
                checkpoint_tag = f"step_{self.global_step}"
                self._save_checkpoint(tag=checkpoint_tag)
                self.console_logger.info(f"Model saved at step {self.global_step}")

            # Clean up GPU memory after each batch
            del batch_data, training_batch, old_logprobs, current_logprobs, loss_outputs
            if ref_logprobs is not None:
                del ref_logprobs

            # Force garbage collection and GPU cache cleanup
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return {
            "avg_loss": np.mean(epoch_losses) if epoch_losses else 0.0,
            "avg_reward": np.mean(epoch_rewards) if epoch_rewards else 0.0,
            "avg_policy_loss": np.mean(epoch_policy_losses) if epoch_policy_losses else 0.0,
            "avg_kl_loss": np.mean(epoch_kl_losses) if epoch_kl_losses else 0.0,
            "num_samples": len(train_root_nodes),
        }

    def _evaluate(
        self,
        eval_root_nodes: List[DialogueNode],
        num_turns: int,
        responses_per_turn: int,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Evaluate model with logging"""

        self.console_logger.info("Starting evaluation...")
        self.policy_model.eval()

        eval_rewards = []
        eval_conversations = []

        with torch.no_grad():
            for root_node in tqdm(eval_root_nodes, desc="Evaluation", disable=self.rank != 0):
                # Execute rollout
                updated_root, conversation_histories = self.rollout.rollout(
                    root_node=root_node,
                    num_turns=num_turns,
                    responses_per_turn=responses_per_turn,
                    **kwargs,
                )

                # Calculate rewards
                asyncio.run(compute_rewards_from_tree(
                    updated_root,
                    self.reward_function,
                    propagate_rewards=True,
                    gamma=self.propagation_gamma,
                    reward_batch_limit=self.reward_batch_limit
                ))

                # Collect leaf node rewards
                leaf_nodes = updated_root.get_leaf_nodes()
                for leaf_node in leaf_nodes:
                    reward = leaf_node.metadata.get("reward", 0.0)
                    eval_rewards.append(reward)

                # Save some conversation samples for inspection
                if len(eval_conversations) < 5 and self.rank == 0:
                    eval_conversations.extend(conversation_histories[:2])

        eval_metrics = {
            "eval_avg_reward": np.mean(eval_rewards) if eval_rewards else 0.0,
            "eval_std_reward": np.std(eval_rewards) if eval_rewards else 0.0,
            "eval_max_reward": np.max(eval_rewards) if eval_rewards else 0,
            "eval_min_reward": np.min(eval_rewards) if eval_rewards else 0,
            "eval_num_samples": len(eval_rewards),
        }

        self.console_logger.info(
            f"Evaluation completed - Average reward: {eval_metrics['eval_avg_reward']:.4f}"
        )

        # Log some conversation samples
        if eval_conversations:
            self._log_conversation_samples(eval_conversations[:3])

        return eval_metrics

    def _log_training_step(
        self, loss_outputs: Dict[str, torch.Tensor], rewards: List[float]
    ) -> None:
        """Log training step metrics"""

        log_data = {
            "step": self.global_step,
            "loss": loss_outputs["loss"].item(),
            "policy_loss": loss_outputs["policy_loss"].item(),
            "kl_loss": loss_outputs["kl_loss"].item(),
            "avg_reward": np.mean(rewards),
            "ratio_mean": loss_outputs.get("ratio_mean", torch.tensor(0.0)).item()
            if isinstance(loss_outputs.get("ratio_mean", 0), torch.Tensor)
            else float(loss_outputs.get("ratio_mean", 0)),
            "num_groups": int(loss_outputs.get("num_groups", 0))
            if not isinstance(loss_outputs.get("num_groups", 0), torch.Tensor)
            else int(loss_outputs["num_groups"].item()),
            "lr": float(self._get_current_lr()),
        }

        if self.logger.enabled:
            self.logger.log_metrics(log_data, step=self.global_step)

        self.console_logger.info(
            f"Step {self.global_step}: Loss={log_data['loss']:.4f}, "
            f"Reward={log_data['avg_reward']:.3f}, KL={log_data['kl_loss']:.4f}, LR={log_data['lr']:.8f}"
        )

    def _log_conversation_samples(
        self, conversations: List[List[Dict[str, str]]]
    ) -> None:
        """Log conversation samples"""

        self.console_logger.info("\n=== Conversation Samples ===")
        for i, conversation in enumerate(conversations):
            self.console_logger.info(f"\n--- Conversation {i+1} ---")
            for turn in conversation:
                role_display = "🧑" if turn["role"] == "user" else "🤖"
                self.console_logger.info(
                    f"{role_display} {turn['role'].title()}: {turn['content'][:100]}..."
                )
        self.console_logger.info("\n" + "=" * 50)

    def _save_checkpoint(self, tag: str = "latest") -> None:
        """Save model bin file only (no checkpoint, optimizer state, etc.)"""

        checkpoint_dir = os.path.join(self.output_dir, "checkpoints")
        checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_{tag}")
        os.makedirs(checkpoint_path, exist_ok=True)

        # Only save model bin file (rank 0 only)
        if self.rank == 0:
            self.policy_model.save_model(checkpoint_path)

        self.console_logger.info(f"Model saved: {tag}")

    def _save_best_model(self) -> None:
        """Save best model with logging"""
        best_model_dir = os.path.join(self.output_dir, "best_model")

        # For FSDP, we need to save the state dict properly
        if isinstance(self.policy_model.model, FSDP):
            full_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            try:
                ctx = FSDP.state_dict_type(
                    self.policy_model.model, StateDictType.FULL_STATE_DICT, full_state_dict_config=full_cfg
                )
            except TypeError:
                ctx = FSDP.state_dict_type(
                    self.policy_model.model, StateDictType.FULL_STATE_DICT, state_dict_config=full_cfg
                )
            with ctx:
                state_dict = self.policy_model.model.state_dict()

            # Only rank 0 saves the model
            if self.rank == 0:
                os.makedirs(best_model_dir, exist_ok=True)
                torch.save(state_dict, os.path.join(best_model_dir, "pytorch_model.bin"))

                # Save tokenizer
                if hasattr(self.tokenizer, 'save_pretrained'):
                    self.tokenizer.save_pretrained(best_model_dir)
        else:
            if self.rank == 0:
                self.policy_model.save_model(best_model_dir)

        if self.logger.enabled and self.rank == 0:
            self.logger.log_artifact(best_model_dir, "best_model")

        self.console_logger.info(f"Best model saved (reward: {self.best_reward:.4f})")

    def _save_epoch_model(self, epoch: int) -> None:
        """Save model for each epoch with logging"""
        epoch_model_dir = os.path.join(self.output_dir, f"epoch_{epoch + 1}")
        
        # For FSDP, we need to save the state dict properly
        if isinstance(self.policy_model.model, FSDP):
            full_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            try:
                ctx = FSDP.state_dict_type(
                    self.policy_model.model, StateDictType.FULL_STATE_DICT, full_state_dict_config=full_cfg
                )
            except TypeError:
                ctx = FSDP.state_dict_type(
                    self.policy_model.model, StateDictType.FULL_STATE_DICT, state_dict_config=full_cfg
                )
            with ctx:
                state_dict = self.policy_model.model.state_dict()

            # Only rank 0 saves the model
            if self.rank == 0:
                os.makedirs(epoch_model_dir, exist_ok=True)
                torch.save(state_dict, os.path.join(epoch_model_dir, "pytorch_model.bin"))

                # Save tokenizer
                if hasattr(self.tokenizer, 'save_pretrained'):
                    self.tokenizer.save_pretrained(epoch_model_dir)
        else:
            if self.rank == 0:
                self.policy_model.save_model(epoch_model_dir)
        
        if self.rank == 0:
            self.console_logger.info(f"Epoch {epoch + 1} model saved to {epoch_model_dir}")

    def _save_final_model(self) -> None:
        """Save final model and artifacts"""
        final_model_dir = os.path.join(self.output_dir, "final_model")

        # For FSDP, we need to save the state dict properly
        if isinstance(self.policy_model.model, FSDP):
            full_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            try:
                ctx = FSDP.state_dict_type(
                    self.policy_model.model, StateDictType.FULL_STATE_DICT, full_state_dict_config=full_cfg
                )
            except TypeError:
                ctx = FSDP.state_dict_type(
                    self.policy_model.model, StateDictType.FULL_STATE_DICT, state_dict_config=full_cfg
                )
            with ctx:
                state_dict = self.policy_model.model.state_dict()

            # Only rank 0 saves the model
            if self.rank == 0:
                os.makedirs(final_model_dir, exist_ok=True)
                torch.save(state_dict, os.path.join(final_model_dir, "pytorch_model.bin"))

                # Save tokenizer
                if hasattr(self.tokenizer, 'save_pretrained'):
                    self.tokenizer.save_pretrained(final_model_dir)
        else:
            if self.rank == 0:
                self.policy_model.save_model(final_model_dir)

        # Save complete training history (only on rank 0)
        if self.rank == 0:
            history_path = os.path.join(self.output_dir, "training_history.json")
            with open(history_path, "w", encoding="utf-8") as f:
                json.dump(self.training_history, f, indent=2, ensure_ascii=False)

            # Save rollout history
            if self.rollout_history:
                rollout_history_path = os.path.join(self.output_dir, "rollout_history.json")
                with open(rollout_history_path, "w", encoding="utf-8") as f:
                    json.dump(self.rollout_history, f, indent=2, ensure_ascii=False)

            # Save reward history
            if self.reward_history:
                reward_history_path = os.path.join(self.output_dir, "reward_history.json")
                with open(reward_history_path, "w", encoding="utf-8") as f:
                    json.dump(self.reward_history, f, indent=2, ensure_ascii=False)

        self.console_logger.info(f"Final model and training history saved to: {self.output_dir}")

    def _log_final_artifacts(self) -> None:
        """Log final artifacts to MLflow"""
        # Log training history
        history_path = os.path.join(self.output_dir, "training_history.json")
        if self.logger.enabled and os.path.exists(history_path):
            self.logger.log_artifact(history_path, "training_history.json")

        # Log rollout history
        rollout_history_path = os.path.join(self.output_dir, "rollout_history.json")
        if self.logger.enabled and os.path.exists(rollout_history_path):
            self.logger.log_artifact(rollout_history_path, "rollout_history.json")

        # Log reward history
        reward_history_path = os.path.join(self.output_dir, "reward_history.json")
        if self.logger.enabled and os.path.exists(reward_history_path):
            self.logger.log_artifact(reward_history_path, "reward_history.json")

    def get_rollout_history(self) -> List[Dict[str, Any]]:
        """Get rollout history"""
        return self.rollout_history

    def get_reward_history(self) -> List[Dict[str, Any]]:
        """Get reward history"""
        return self.reward_history

    def _sync_fsdp_params_to_vllm(self, module, prefix: str = "", visited=None, rank=0, leader_rank=0):
        """Memory-efficient post-order traversal of FSDP modules to extract full parameters and sync with vLLM."""
        # For FSDP, we need to recurse into children and also use summon_full_params
        # if visited is None:
        #     visited = set()


        try:
            # 仅在最外层 FSDP 上执行；如果不是 FSDP，直接返回
            if not isinstance(module, FSDP):
                return

            # 所有 rank 必须一起进入 context；只有 leader_rank 负责把权重写回 vLLM
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.barrier()
            with torch.no_grad():
                with FSDP.summon_full_params(module, recurse=True, writeback=False):
                    for name, param in module.named_parameters(recurse=True):
                        fixed = self._fix_param_name_to_vllm(
                            name,
                            extra_prefixes=["_fsdp_wrapped_module.", "_checkpoint_wrapped_module."]
                        )
                        if rank == leader_rank:
                            self.rollout.policy_model.vllm_client.update_named_param(fixed, param.data)
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.barrier()
        except Exception as e:
            self.console_logger.error(f"Error in FSDP parameter sync: {e}")
            raise

    # from torch.distributed.fsdp import FullStateDictConfig, StateDictType



    def _check_param_full_state_dict(self, root_module: torch.nn.Module):
        if not isinstance(root_module, FSDP):
            return

        full_cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        try:
            ctx = FSDP.state_dict_type(
                root_module, StateDictType.FULL_STATE_DICT, full_state_dict_config=full_cfg
            )
        except TypeError:
            ctx = FSDP.state_dict_type(
                root_module, StateDictType.FULL_STATE_DICT, state_dict_config=full_cfg
            )

        # 先拿 FULL_STATE_DICT（所有 rank 都要调）
        with torch.no_grad():
            with ctx:
                sd = root_module.state_dict()

        # —— 关键改动：summon_full_params 也要所有 rank 一起进入 ——
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        names_from_iter, numel_from_iter = [], 0
        with torch.no_grad():
            with FSDP.summon_full_params(root_module, recurse=True, writeback=False):
                if self.rank == 0:  # 只有 rank0 做遍历，别阻塞其他 rank
                    for n, p in root_module.named_parameters(recurse=True, remove_duplicate=False):
                        names_from_iter.append(n)
                        numel_from_iter += p.numel()
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

        if self.rank == 0:
            names_from_sd = list(sd.keys())
            if set(names_from_iter) != set(names_from_sd):
                self.console_logger.error(
                    "FSDP FULL_STATE_DICT names mismatch with named_parameters()"
                )
                raise RuntimeError("FSDP FULL_STATE_DICT names mismatch")
            else:
                self.console_logger.info(f"FSDP FULL_STATE_DICT names OK: {len(names_from_iter)} params, {numel_from_iter} numel")


    def _sync_fsdp1_params_to_vllm(self, module: torch.nn.Module, rank: int, leader_rank: int, prefix: str = "", visited=None):
        """Memory-efficient post-order traversal of FSDP modules to extract full parameters and sync with vLLM."""
        # For FSDP1, we need to recurse into children and also use summon_full_params
        if visited is None:
            visited = set()


        if isinstance(module, FSDP):
            with FSDP.summon_full_params(module, recurse=True, writeback=False):
                for param_name, param in module.named_parameters(recurse=True):
                    full_name = f"{prefix}.{param_name}" if prefix else param_name
                    full_name = self._fix_param_name_to_vllm(full_name, extra_prefixes=["_fsdp_wrapped_module."])

                    if full_name in visited:
                        continue  # skip FSDP subtrees already traversed
                    visited.add(full_name)

                    if rank == leader_rank:
                        self.rollout.policy_model.vllm_client.update_named_param(full_name, param.data)
        else:
            for child_name, child_module in module.named_children():
                child_prefix = f"{prefix}.{child_name}" if prefix else child_name
                self._sync_fsdp1_params_to_vllm(
                    child_module, rank=rank, leader_rank=leader_rank, prefix=child_prefix, visited=visited
                )  # recurse into the child