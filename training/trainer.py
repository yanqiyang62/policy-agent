"""GRPO trainer with pluggable logging backends (MLflow or TensorBoard)"""

import asyncio
import copy
import gc
import importlib.util
import json
import os
import random
import shutil
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from losses.grpo import GrpoLoss
from models.base import ModelInterface
from models.online_model import OnlineModel
from models.openai_model import OpenAIModel
from rollouts.base import BaseRollout
from rollouts.dialogue_node import DialogueNode
from training.logger import ConsoleLogger
from torch.cuda import _memory_viz as mv
from .data_utils import (
    RolloutDataCollator,
    compute_rewards_from_tree,
    create_training_batch,
    execute_rollout_batch,
    parse_rollout_data,
)
from .deepspeed_utils import initialize_deepspeed, save_deepspeed_checkpoint
from .early_stopping import EarlyStopping

_MLFLOW_AVAILABLE = importlib.util.find_spec("mlflow") is not None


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


class GRPOTrainer:
    """GRPO trainer with pluggable logging (MLflow or TensorBoard) and comprehensive logging"""

    def __init__(
        self,
        policy_model: OnlineModel,
        rollout: BaseRollout,
        reward_function: Optional[callable],
        tokenizer: Any,
        reference_model: Optional[ModelInterface] = None,
        reward_model_fn: Optional[callable] = None,
        deepspeed_config: Optional[Dict[str, Any]] = None,
        output_dir: str = "./outputs",
        logging_steps: int = 10,
        save_steps: int = 500,
        save_at_steps: Optional[List[int]] = None,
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
        rank: int = 0,  # Add rank parameter
        world_size: int = 1,  # Add world_size parameter
        console_logger: Optional[ConsoleLogger] = None,  # Add console_logger parameter
        rollout_use_vllm: bool = False,
        enable_thinking: bool = False,
        use_async_remote_vllm_rollout: bool = False,
        sample_rollout_step: Optional[int] = None,  # Step interval for sampling rollout responses
        compute_entropy: bool = True,  # Whether to compute and log entropy
        propagation_gamma: float = 0.5,
        reward_batch_limit: int = 80,
        group_size: Optional[int] = None,
        global_batch_size: Optional[int] = None,
        sample_per_rank_size: Optional[int] = None,
        **kwargs: Any,
    ):
        """Initialize GRPO trainer

        Args:
            policy_model: Policy model (to be trained)
            rollout: Rollout instance
            reward_function: Reward calculation function
            tokenizer: Tokenizer
            reference_model: Reference model (for KL divergence, optional)
            deepspeed_config: DeepSpeed configuration
            output_dir: Output directory
            logging_steps: Logging interval
            save_steps: Save interval
            eval_steps: Evaluation interval
            max_length: Maximum sequence length
            warmup_steps: Warmup steps
            weight_decay: Weight decay
            lr_scheduler_type: Learning rate scheduler type
            gradient_checkpointing: Whether to use gradient checkpointing
            experiment_name: Experiment name (for MLflow backend)
            run_name: Run name (for MLflow backend)
            log_rollout_history: Whether to log rollout conversation history
            log_reward_details: Whether to log detailed reward information
            rank: Process rank for distributed training
            world_size: Total number of processes for distributed training
            console_logger: Console logger instance (optional, will create one if not provided)
            rollout_use_vllm: Whether to use vllm for rollout
            use_async_remote_vllm_rollout: Whether to use async rollout for remote vLLM or OpenAI API models
            sample_rollout_step: Step interval for sampling rollout responses (None to disable)
            compute_entropy: Whether to compute and log entropy for policy model responses
            group_size: Number of responses/trajectories per prompt used for GRPO grouping
            global_batch_size: Total number of responses per optimization step across all ranks
            sample_per_rank_size: Number of responses assigned to each rank (must divide global_batch_size)
            **kwargs: Other parameters
        """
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
        self.enable_thinking = enable_thinking
        self.use_async_remote_vllm_rollout = use_async_remote_vllm_rollout
        self.sample_rollout_step = sample_rollout_step
        self.compute_entropy = compute_entropy
        self.propagation_gamma = float(propagation_gamma)
        self.reward_batch_limit = int(reward_batch_limit)
        self.default_group_size = int(group_size) if group_size else None
        self.default_global_batch_size = (
            int(global_batch_size) if global_batch_size else None
        )
        self.default_sample_per_rank_size = (
            int(sample_per_rank_size) if sample_per_rank_size else None
        )
        # self.mock_mode = True
        
        # Use provided console logger or create a new one
        if console_logger is not None:
            self.console_logger = console_logger
        else:
            self.console_logger = ConsoleLogger("GRPO", rank=rank)
        
        # Determine if async rollout should be enabled
        # Only enable async for remote vLLM or OpenAI API models
        if self.rank == 0:
            is_openai_model = isinstance(self.rollout.actor_model, OpenAIModel)
            self.use_async_rollout = use_async_remote_vllm_rollout and (rollout_use_vllm or is_openai_model)
        
            if use_async_remote_vllm_rollout and not (rollout_use_vllm or is_openai_model):
                self.console_logger.warning(
                    "use_async_remote_vllm_rollout is enabled but neither remote vLLM nor OpenAI model is used. "
                    "Async rollout will be disabled."
                )

            os.makedirs(output_dir, exist_ok=True)

        # Initialize loss function
        self.grpo_loss = GrpoLoss()

        # Data collator
        self.data_collator = RolloutDataCollator(
            tokenizer=tokenizer, max_length=max_length
        )

        # DeepSpeed initialization
        self.deepspeed_config = deepspeed_config
        self.deepspeed_engine = None
        self.optimizer = None

        if deepspeed_config:
            self._initialize_deepspeed()

        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_reward = float("-inf")
        self.training_history = []

        # Rollout history storage
        self.rollout_history = []
        self.reward_history = []

        # Gradient checkpointing
        if gradient_checkpointing and hasattr(
            policy_model.model, "gradient_checkpointing_enable"
        ):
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
            if self.deepspeed_engine and hasattr(self.deepspeed_engine, "get_lr"):
                lr = self.deepspeed_engine.get_lr()
                if isinstance(lr, (list, tuple)):
                    return float(lr[0]) if lr else 0.0
                return float(lr)
            if self.optimizer and hasattr(self.optimizer, "param_groups"):
                groups = self.optimizer.param_groups
                if groups:
                    return float(groups[0].get("lr", 0.0))
            return 0.0
        except Exception:
            return 0.0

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
                except Exception as e:
                    print(f'error in user reward function: {e}')
                    total += 0.0
            if rmodel is not None:
                try:
                    total += float(rmodel(node, history))
                except Exception as e:
                    print(f'error in reward model function: {e}')
                    total += 0.0
            return total

        return _combined

    def _initialize_deepspeed(self) -> None:
        """Initialize DeepSpeed"""
        try:
            engine, optimizer = initialize_deepspeed(
                model=self.policy_model.model,
                config=self.deepspeed_config,
            )

            self.policy_model.enable_deepspeed(engine)
            self.deepspeed_engine = engine
            self.optimizer = optimizer

            self.console_logger.info(
                f"DeepSpeed initialized with ZeRO stage {self.deepspeed_config.get('zero_optimization', {}).get('stage', 0)}"
            )

            self.console_logger.info(f"Initial LR: {self._get_current_lr():.6e}")

        except Exception as e:
            self.console_logger.error(f"Failed to initialize DeepSpeed: {e}")
            self.console_logger.warning("Falling back to standard training...")
            self.deepspeed_config = None

    def _log_rollout_conversation(
        self,
        root_node: DialogueNode,
        step: int,
    ) -> None:
        """Log rollout conversation history from updated_root_nodes
        
        Extracts rollout information with shared history:
        - Shared conversation messages (from root to first branching point)
        - Multiple rollout branches (different children responses)
        - Corresponding rewards for each branch
        
        Args:
            root_node: Root node after rollout (contains children with rewards)
            step: Training step
        """
        if not self.log_rollout_history or not self.logger.enabled or self.rank != 0:
            return

        if not root_node or not root_node.children:
            return

        # Find first branching point (where children diverge)
        first_branch_node = root_node._find_first_branch_node()
        
        # Get shared history: from system to root_node (user) - complete history
        # This includes system messages and all messages up to and including root_node
        shared_history = root_node.get_conversation_history(
            system_messages_key="system_messages_assistant"
        )
        # shared_history now contains: [system_msgs..., root_node message]
        
        # Get all leaf nodes for extracting branches
        if first_branch_node is None:
            # No branching: get all leaf nodes from root
            leaf_nodes = root_node.get_leaf_nodes()
        else:
            # Get all leaf nodes from first branching point
            leaf_nodes = first_branch_node.get_leaf_nodes()
        
        # Extract rollout branches: each branch contains only the divergent part (from first branch to leaf)
        rollout_branches = []
        for i, leaf_node in enumerate(leaf_nodes):
            # Get path from leaf to root
            path_to_root = leaf_node.get_path_to_root()
            path_to_root.reverse()  # Reverse to get root->leaf order
            
            # Extract only the divergent part (from first_branch_node to leaf)
            if first_branch_node is None:
                # No branching: include all nodes from root to leaf
                branch_nodes = path_to_root
            else:
                # Find first_branch_node in the path and get nodes from there to leaf
                branch_start_idx = None
                for idx, node in enumerate(path_to_root):
                    if id(node) == id(first_branch_node):
                        branch_start_idx = idx
                        break
                
                if branch_start_idx is not None:
                    # Get nodes from first_branch_node to leaf (inclusive)
                    branch_nodes = path_to_root[branch_start_idx:]
                else:
                    # Fallback: use full path
                    branch_nodes = path_to_root
            
            # Convert to conversation format (only divergent children responses)
            branch_messages = [{"role": node.role, "content": node.message} for node in branch_nodes]
            
            # Get reward from leaf node metadata
            reward = leaf_node.metadata.get(
                "propagated_reward",
                leaf_node.metadata.get("reward", 0.0)
            )
            
            rollout_branches.append({
                "branch_id": i,
                "messages": branch_messages,  # Only divergent part (children responses)
                "reward": reward,
                "depth": leaf_node.depth,
                "is_terminal": leaf_node.is_terminal,
                "terminal_reason": leaf_node.terminal_reason,
            })

        # Build rollout data structure
        rollout_data = {
            "step": step,
            "epoch": self.epoch,
            "shared_history": shared_history,  # Shared conversation (from root to first branch)
            "num_branches": len(rollout_branches),
            "rollout_branches": rollout_branches,  # Each branch contains only divergent children
            "timestamp": datetime.now().isoformat(),
        }

        # Store in memory
        self.rollout_history.append(rollout_data)

        rollout_output_dir = os.path.join(self.output_dir, "rollouts")
        os.makedirs(rollout_output_dir, exist_ok=True)
        # Log to MLflow as artifact
        rollout_file = os.path.join(rollout_output_dir, f"rollout_step_{step}.json")
        with open(rollout_file, "w", encoding="utf-8") as f:
            json.dump(rollout_data, f, indent=2, ensure_ascii=False)

        self.logger.log_artifact(rollout_file, f"rollouts/step_{step}")

        # # Clean up temporary file only for MLflow backend
        # if self._mlflow_enabled():
        #     os.remove(rollout_file)

    def _sample_rollout_responses(
        self,
        train_root_nodes: List[DialogueNode],
        num_turns: int = 3,
        responses_per_turn: int = 2,
        num_samples: int = 2,
        **kwargs: Any,
    ) -> None:
        """Sample rollout responses to see how the current model answers.
        
        Args:
            train_root_nodes: Training root nodes to sample from
            num_turns: Number of dialogue turns per rollout
            responses_per_turn: Number of responses per turn
            num_samples: Number of samples to collect (default: 2)
        """
        if self.rank != 0 or not train_root_nodes:
            return
        
        self.console_logger.info(f"\n[Step {self.global_step}] Sampling {num_samples} rollout responses...")
        
        # Randomly sample root nodes
        sample_nodes = random.sample(train_root_nodes, min(num_samples, len(train_root_nodes)))
        
        for sample_idx, root_node in enumerate(sample_nodes):
            try:
                # Create a fresh copy of the root node to avoid modifying the original
                sample_root = copy.deepcopy(root_node)
                
                # Execute rollout to see current model responses
                updated_root, conversation_histories = self.rollout.rollout(
                    root_node=sample_root,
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
                leaf_rewards = [leaf.metadata.get("reward", 0.0) for leaf in leaf_nodes]
                
                # Log the sampled responses
                self.console_logger.info(f"\n--- Sample {sample_idx + 1}/{len(sample_nodes)} ---")
                self.console_logger.info(f"Root message: {root_node.message[:200]}...")
                self.console_logger.info(f"Number of conversation branches: {len(conversation_histories)}")
                self.console_logger.info(f"Rewards: {[f'{r:.4f}' for r in leaf_rewards]}")
                
                # Log first conversation branch in detail
                if conversation_histories:
                    self.console_logger.info(f"\nConversation Branch 0:")
                    for turn_idx, turn in enumerate(conversation_histories[0]):
                        role_display = "🧑" if turn["role"] == "user" else "🤖"
                        content_preview = turn["content"][:150] + "..." if len(turn["content"]) > 150 else turn["content"]
                        self.console_logger.info(f"  {role_display} {turn['role'].title()}: {content_preview}")
                
                # Store in rollout history
                if self.log_rollout_history:
                    self._log_rollout_conversation(
                        root_node=root_node,
                        conversation_history=conversation_histories,
                        rewards=leaf_rewards,
                        step=self.global_step,
                    )
                    
            except Exception as e:
                self.console_logger.error(f"Error sampling rollout response {sample_idx + 1}: {e}")
                continue
        
        self.console_logger.info("")  # Add blank line for readability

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
        """Broadcasts DialogueNode objects from src_rank to all ranks.
        
        Args:
            root_nodes: List of DialogueNode objects to broadcast
            src_rank: Source rank to broadcast from
            
        Returns:
            Broadcasted DialogueNode objects
        """
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            return root_nodes

        # Ensure root_nodes is a list
        if not isinstance(root_nodes, list):
            raise ValueError("root_nodes must be a list.")
        
        # Use all_gather_object to collect data from all ranks
        # Since only src_rank has data, others will have empty lists
        gathered_lists = [None for _ in range(torch.distributed.get_world_size())]
        torch.distributed.all_gather_object(gathered_lists, root_nodes)

        # Flatten the gathered lists into a single list
        return [item for lst in gathered_lists for item in lst if lst is not None]

    def _scatter_dialogue_nodes(self, all_processed_nodes: List[DialogueNode], src_rank: int, local_batch_sizes: List[int]) -> List[DialogueNode]:
        """Scatters DialogueNode objects from src_rank to all ranks based on batch sizes.
        
        Args:
            all_processed_nodes: All processed DialogueNode objects on src_rank
            src_rank: Source rank to scatter from
            local_batch_sizes: List of batch sizes for each rank
            
        Returns:
            Scattered DialogueNode objects for current rank
        """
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

    def _assign_group_ids(self, nodes: List[DialogueNode]) -> None:
        """Attach deterministic group ids to dialogue nodes."""
        for gid, node in enumerate(nodes):
            if node.metadata is None:
                node.metadata = {}
            node.metadata["group_id"] = gid

    def _distribute_batch_across_ranks(
        self,
        full_batch_data: List[Dict[str, Any]],
        *,
        sample_per_rank_size: int,
        global_batch_size: int,
        leader_rank: int = 0,
    ) -> List[Dict[str, Any]]:
        """Scatter response-level batch data to each rank."""
        dist_enabled = torch.distributed.is_available() and torch.distributed.is_initialized()
        if not dist_enabled:
            if len(full_batch_data) != global_batch_size:
                raise ValueError(
                    f"Expected {global_batch_size} samples but got {len(full_batch_data)}"
                )
            return full_batch_data

        world_size = torch.distributed.get_world_size()
        if self.rank == leader_rank:
            if len(full_batch_data) != global_batch_size:
                raise ValueError(
                    f"Leader batch size {len(full_batch_data)} != configured {global_batch_size}"
                )
            chunks: List[List[Dict[str, Any]]] = []
            start = 0
            for _ in range(world_size):
                end = start + sample_per_rank_size
                chunks.append(full_batch_data[start:end])
                start = end
        else:
            chunks = [None for _ in range(world_size)]

        recv = [None]
        torch.distributed.scatter_object_list(recv, chunks, src=leader_rank)
        return recv[0] if recv[0] is not None else []

    def _distribute_prompt_nodes_to_ranks(
        self,
        *,
        processed_root_nodes: List[DialogueNode],
        full_batch_data: List[Dict[str, Any]],
        sample_per_rank_size: int,
        leader_rank: int = 0,
    ) -> List[DialogueNode]:
        """Scatter DialogueNode parents that correspond to each rank's prompts."""
        dist_enabled = torch.distributed.is_available() and torch.distributed.is_initialized()
        if not dist_enabled:
            return processed_root_nodes

        world_size = torch.distributed.get_world_size()
        if self.rank == leader_rank:
            total_samples = len(full_batch_data)
            expected_samples = sample_per_rank_size * world_size
            if total_samples != expected_samples:
                raise ValueError(
                    "Mismatch between rollout samples and sample_per_rank_size when scattering nodes. "
                    f"Got samples={total_samples}, expected={expected_samples} "
                    f"(sample_per_rank_size={sample_per_rank_size}, world_size={world_size})."
                )

            group_id_to_node: Dict[int, DialogueNode] = {}
            for idx, node in enumerate(processed_root_nodes):
                if node.metadata is None:
                    node.metadata = {}
                gid = node.metadata.get("group_id", idx)
                node.metadata["group_id"] = gid
                group_id_to_node[gid] = node

            node_chunks: List[List[DialogueNode]] = []
            start = 0
            for _ in range(world_size):
                end = start + sample_per_rank_size
                chunk_nodes: List[DialogueNode] = []
                seen_group_ids = set()
                for sample in full_batch_data[start:end]:
                    gid = sample.get("group_id")
                    if gid is None or gid in seen_group_ids:
                        continue
                    node = group_id_to_node.get(gid)
                    if node is not None:
                        chunk_nodes.append(node)
                        seen_group_ids.add(gid)
                node_chunks.append(chunk_nodes)
                start = end
        else:
            node_chunks = [None for _ in range(world_size)]

        recv_nodes = [None]
        torch.distributed.scatter_object_list(recv_nodes, node_chunks, src=leader_rank)
        return recv_nodes[0] if recv_nodes[0] is not None else []

    def _compute_group_reward_statistics(
        self, rewards: torch.Tensor, group_ids: torch.Tensor, eps: float = 1e-6
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Gather rewards/group_ids across ranks and compute per-sample group stats."""
        if rewards.ndim != 1 or group_ids.ndim != 1:
            raise ValueError("rewards and group_ids must be 1D tensors when computing stats.")
        if rewards.shape[0] != group_ids.shape[0]:
            raise ValueError("rewards and group_ids must have the same length.")

        dist_enabled = torch.distributed.is_available() and torch.distributed.is_initialized()
        local_rewards = rewards.detach().cpu().tolist()
        local_group_ids = group_ids.detach().cpu().tolist()

        if dist_enabled:
            world_size = torch.distributed.get_world_size()
            gathered_rewards: List[Optional[List[float]]] = [None for _ in range(world_size)]
            gathered_group_ids: List[Optional[List[int]]] = [None for _ in range(world_size)]
            torch.distributed.all_gather_object(gathered_rewards, local_rewards)
            torch.distributed.all_gather_object(gathered_group_ids, local_group_ids)
        else:
            gathered_rewards = [local_rewards]
            gathered_group_ids = [local_group_ids]

        group_summaries: Dict[int, Dict[str, float]] = {}
        for reward_list, gid_list in zip(gathered_rewards, gathered_group_ids):
            if reward_list is None or gid_list is None:
                continue
            for gid, reward in zip(gid_list, reward_list):
                stats = group_summaries.setdefault(int(gid), {"sum": 0.0, "sum_sq": 0.0, "count": 0.0})
                stats["sum"] += float(reward)
                stats["sum_sq"] += float(reward) * float(reward)
                stats["count"] += 1.0

        local_means = []
        local_stds = []
        for gid in local_group_ids:
            stats = group_summaries.get(int(gid))
            if not stats or stats["count"] == 0:
                local_means.append(0.0)
                local_stds.append(1.0)
                continue
            mean = stats["sum"] / stats["count"]
            variance = max(stats["sum_sq"] / stats["count"] - mean * mean, 0.0)
            std = np.sqrt(variance)
            local_means.append(mean)
            local_stds.append(max(std, eps))

        means_tensor = torch.tensor(local_means, dtype=rewards.dtype, device=rewards.device)
        stds_tensor = torch.tensor(local_stds, dtype=rewards.dtype, device=rewards.device)
        return means_tensor, stds_tensor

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
        max_train_steps: Optional[int] = None,
        early_stopping_patience: Optional[int] = None,
        early_stopping_threshold: float = 0.01,
        reward_convergence_window: int = 5,
        group_size: Optional[int] = None,
        global_batch_size: Optional[int] = None,
        sample_per_rank_size: Optional[int] = None,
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
            max_train_steps: Maximum number of training steps (overrides num_epochs if set)
            early_stopping_patience: Steps with no improvement before stopping
            early_stopping_threshold: Minimum reward improvement threshold
            reward_convergence_window: Window size for reward moving average
            group_size: Responses per prompt to include in a GRPO group
            global_batch_size: Total responses per optimization step (prompts * group_size)
            sample_per_rank_size: Responses processed by each rank
            **kwargs: Other parameters

        Returns:
            Training history
        """
        self.console_logger.info("Starting GRPO training with logging:")
        self.console_logger.info(f"Training samples: {len(train_root_nodes)}")
        self.console_logger.info(f"Epochs: {num_epochs}")
        self.console_logger.info(f"Dialogue turns: {num_turns}")


        resolved_group_size = int(
            group_size or self.default_group_size or responses_per_turn
        )
        responses_per_turn = resolved_group_size

        global_prompt_batch = int(batch_size)
        if global_prompt_batch <= 0:
            raise ValueError("batch_size must be positive and represents total prompts across all ranks.")
        effective_world_size = max(1, self.world_size)
        total_samples = global_prompt_batch * resolved_group_size
        if total_samples % effective_world_size != 0:
            raise ValueError(
                "batch_size * group_size must be divisible by world_size when sample_per_rank_size is not provided. "
                f"Got batch_size*group_size={total_samples}, world_size={effective_world_size}."
            )

        resolved_sample_per_rank_size = sample_per_rank_size if sample_per_rank_size is not None else total_samples // effective_world_size

        if resolved_sample_per_rank_size <= 0:
            raise ValueError("sample_per_rank_size must be positive.")
        if resolved_group_size % resolved_sample_per_rank_size != 0:
            raise ValueError(
                "group_size must be divisible by sample_per_rank_size. "
                f"Got group_size={resolved_group_size}, sample_per_rank_size={resolved_sample_per_rank_size}."
            )

        prompts_total = global_prompt_batch

        provided_global = (
            global_batch_size
            if global_batch_size is not None
            else self.default_global_batch_size
        )
        expected_global = resolved_sample_per_rank_size * effective_world_size
        if provided_global is not None:
            if int(provided_global) != expected_global:
                raise ValueError(
                    "global_batch_size must equal sample_per_rank_size * world_size. "
                    f"Got global_batch_size={int(provided_global)}, "
                    f"sample_per_rank_size={resolved_sample_per_rank_size}, "
                    f"world_size={effective_world_size}."
                )
            resolved_global_batch_size = int(provided_global)
        else:
            resolved_global_batch_size = expected_global

        self.console_logger.info(f"Responses(samples) per prompt (group_size): {resolved_group_size}")
        self.console_logger.info(f"All prompts: {global_prompt_batch}")
        self.console_logger.info(f"Samples per rank: {resolved_sample_per_rank_size}")
        self.console_logger.info(f"Samples per step (global): {prompts_total}")
        self.console_logger.info(f"Global responses per step: {resolved_global_batch_size}")
        self.console_logger.info(f"Batch size (global prompts): {global_prompt_batch}")
        self.console_logger.info(f"KL coefficient: {kl_coef}")
        self.console_logger.info(f"Clipping coefficient: {clip_coef}")
        
        # Early stopping configuration
        if max_train_steps:
            self.console_logger.info(f"Max training steps: {max_train_steps}")
        if early_stopping_patience:
            self.console_logger.info(f"Early stopping patience: {early_stopping_patience}")
            self.console_logger.info(f"Early stopping threshold: {early_stopping_threshold}")
            self.console_logger.info(f"Reward convergence window: {reward_convergence_window}")
        
        # Initialize early stopping
        early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            threshold=early_stopping_threshold,
            window_size=reward_convergence_window,
            max_steps=max_train_steps,
        )

        start_time = time.time()
        # Log training configuration (only on rank 0)
        if self.logger.enabled and self.rank == 0:
            self.logger.log_params(
                {
                    "num_epochs": num_epochs,
                    "num_turns": num_turns,
                    "responses_per_turn": resolved_group_size,
                    "prompts_global": global_prompt_batch,
                    "samples_per_rank": resolved_sample_per_rank_size,
                    "samples_per_step": prompts_total,
                    "group_size": resolved_group_size,
                    "global_batch_size": resolved_global_batch_size,
                    "kl_coef": kl_coef,
                    "clip_coef": clip_coef,
                    "train_samples": len(train_root_nodes),
                    "eval_samples": len(eval_root_nodes) if eval_root_nodes else 0,
                }
            )

        for epoch in range(num_epochs):
            self.epoch = epoch
            self.console_logger.info(f"\n=== Epoch {epoch + 1}/{num_epochs} ===")

            # Train one epoch
            train_metrics = self._train_epoch(
                train_root_nodes=train_root_nodes,
                num_turns=num_turns,
                    responses_per_turn=resolved_group_size,
                batch_size=global_prompt_batch,
                kl_coef=kl_coef,
                clip_coef=clip_coef,
                    group_size=resolved_group_size,
                    global_batch_size=resolved_global_batch_size,
                    sample_per_rank_size=resolved_sample_per_rank_size,
                **kwargs,
            )

            # Evaluation (only on rank 0)
            eval_metrics = {}
            if eval_root_nodes and do_evaluation and self.rank == 0:
                eval_metrics = self._evaluate(
                    eval_root_nodes=eval_root_nodes,
                    num_turns=num_turns,
                    responses_per_turn=resolved_group_size,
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

            # Save model after each epoch
            # For ZeRO-3, all ranks must participate (handled in _save_epoch_model)
            # For non-ZeRO-3, only rank 0 saves (handled in _should_save_on_this_rank)
            self._save_epoch_model(epoch)

            # Save best model (only on rank 0)
            if self.rank == 0:
                current_reward = eval_metrics.get(
                    "eval_avg_reward", train_metrics.get("avg_reward", 0)
                )
                if current_reward > self.best_reward:
                    self.best_reward = current_reward
                #     self._save_best_model()

                #     # Log best reward
                #     if self.logger.enabled:
                #         self.logger.log_metrics(
                #             {"best_reward": float(self.best_reward)}, step=self.global_step
                #         )
            
            # Check early stopping (all ranks need to check)
            current_reward = eval_metrics.get(
                "eval_avg_reward", train_metrics.get("avg_reward", 0)
            )
            should_stop, stop_reason = early_stopping.should_stop(current_reward)
            
            if should_stop:
                self.console_logger.info(f"\n早停触发: {stop_reason}")
                
                # Get early stopping statistics
                es_stats = early_stopping.get_stats()
                if self.logger.enabled and self.rank == 0:
                    self.logger.log_metrics(
                        {
                            "early_stop/best_reward": es_stats["best_reward"],
                            "early_stop/best_step": es_stats["best_step"],
                            "early_stop/no_improvement_count": es_stats["no_improvement_count"],
                            "early_stop/reward_ma": es_stats["reward_ma"],
                            "early_stop/reward_improvement": es_stats["reward_improvement"],
                        },
                        step=self.global_step
                    )
                
                break



        total_time = time.time() - start_time
        self.console_logger.info(f"\nTraining completed! Total time: {total_time:.2f} seconds")

        # Save final model and artifacts
        # For ZeRO-3, all ranks must participate (handled in _save_final_model)
        # For non-ZeRO-3, only rank 0 saves (handled in _should_save_on_this_rank)
        self._save_final_model()

        # Log final artifacts (only on rank 0)
        if self.rank == 0:
            if self.logger.enabled:
                self._log_final_artifacts()

            # End logging run
            if self.logger.enabled:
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
        extra_prefixes = extra_prefixes or []
        prefixes = ["_checkpoint_wrapped_module."] + extra_prefixes
        for prefix in prefixes:
            name = name.replace(prefix, "")
        return name

    def sync_empty_cache(self):
        import torch.distributed as dist
        import deepspeed
        if dist.is_initialized():
            dist.barrier()
        deepspeed.get_accelerator().empty_cache()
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
        *,
        group_size: int,
        global_batch_size: int,
        sample_per_rank_size: int,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Train one epoch with logging"""

        self.policy_model.train()
        epoch_losses = []
        epoch_rewards = []
        epoch_kl_losses = []
        epoch_policy_losses = []

        # Store train_root_nodes for sampling during training
        self._current_train_root_nodes = train_root_nodes

        dist_enabled = torch.distributed.is_available() and torch.distributed.is_initialized()
        world_size = torch.distributed.get_world_size() if dist_enabled else 1
        leader_rank = 0

        train_nodes: List[DialogueNode] = []
        num_batches = 0
        if self.rank == leader_rank:
            # Process training data in batches only on the leader rank
            random.shuffle(train_root_nodes)
            for root_node in train_root_nodes:
                stack = [root_node]
                while stack:
                    current = stack.pop()
                    # Filter out is_gen children
                    current.children = [child for child in current.children if not child.is_gen]
                    # Add remaining children to stack for processing
                    stack.extend(current.children)
                train_nodes.extend(root_node.get_leaf_nodes())
            num_batches = (len(train_nodes) + batch_size - 1) // batch_size

            if self.rank == leader_rank:
                depths = [node.depth for node in train_nodes]
                if depths:
                    avg_depth = float(np.mean(depths))
                    uniform = (min(depths) == max(depths))
                    if uniform:
                        self.console_logger.info(
                            f"Current turn nodes depth: all {depths[0]} (avg={avg_depth:.2f})"
                        )
                    else:
                        self.console_logger.info(
                            f"Current turn nodes depth avg={avg_depth:.2f}, min={min(depths)}, max={max(depths)}"
                        )

        if dist_enabled:
            device = self.policy_model.device if torch.cuda.is_available() else torch.device("cpu")
            num_batches_tensor = torch.tensor([num_batches], dtype=torch.long, device=device)
            torch.distributed.broadcast(num_batches_tensor, src=leader_rank)
            num_batches = int(num_batches_tensor.item())
        else:
            # Single-rank training already has num_batches computed above
            pass

        if self.rank == 0:
            progress_bar = tqdm(range(num_batches), desc=f"Training Epoch {self.epoch + 1}")
        else:
            progress_bar = range(num_batches)
        for batch_idx in progress_bar:
            if self.rank == leader_rank:
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, len(train_nodes))
                batch_root_nodes = train_nodes[start_idx:end_idx]
            # torch.cuda.memory._record_memory_history(enabled="all", stacks="all", max_entries=100000)

            global_batch_for_logging: Optional[List[Dict[str, Any]]] = None
            local_updated_root_nodes: Optional[List[DialogueNode]] = None

            # if rollout_use_vllm, gather all batch_root_nodes to rank 0, do rollout, then scatter response data
            if self.rollout_use_vllm:
                if self.rank == leader_rank:
                    self._assign_group_ids(batch_root_nodes)

                # Update model parameters to vllm on rank leader_rank
                zero_stage = self.deepspeed_config.get("zero_optimization", {}).get("stage", 0)
                if zero_stage == 3:  # zero 3
                    import deepspeed

                    gather_if_zero3 = deepspeed.zero.GatheredParameters
                    for name, param in self.policy_model.model.named_parameters():
                        name = self._fix_param_name_to_vllm(name)
                        with gather_if_zero3([param]):
                            if self.rank == leader_rank:
                                self.rollout.policy_model.update_named_parameter(name, param.data)
                    if self.rank == leader_rank:
                        self.rollout.policy_model.reset_prefix_cache()
                        self.console_logger.info("zero 3: Updated model parameters to vllm")
                else:
                    if self.rank == leader_rank:
                        self.rollout.policy_model.update_model_parameters(self.policy_model.model)
                        self.rollout.policy_model.reset_prefix_cache()
                        self.console_logger.info("Updated model parameters to vllm")

                if self.rank == leader_rank:
                    rollout_start_time = time.time()
                    rollout_mode = "async" if self.use_async_rollout else "sync"
                    processed_root_nodes = execute_rollout_batch(
                        rollout=self.rollout,
                        root_nodes=batch_root_nodes,
                        num_turns=num_turns,
                        responses_per_turn=responses_per_turn,
                        reward_function=self.reward_function,
                        use_async=self.use_async_rollout,
                        enable_thinking=self.enable_thinking,
                        propagation_gamma=self.propagation_gamma,
                        reward_batch_limit=self.reward_batch_limit,
                        **kwargs,
                    )
                    rollout_end_time = time.time()
                    self.console_logger.info(
                        f"Rollout {rollout_mode} time: {rollout_end_time - rollout_start_time:.2f} seconds"
                    )
                    self.console_logger.info(
                        f"Rollout {rollout_mode} node numbers: {len(batch_root_nodes)}, "
                        f"response_per_turn: {responses_per_turn}, num_turns: {num_turns}"
                    )
                    full_batch_data = parse_rollout_data(processed_root_nodes, batch_root_nodes)
                    global_batch_for_logging = full_batch_data
                else:
                    processed_root_nodes = []
                    full_batch_data = []

                if dist_enabled:
                    torch.distributed.barrier()

                batch_data = self._distribute_batch_across_ranks(
                    full_batch_data,
                    sample_per_rank_size=sample_per_rank_size,
                    global_batch_size=global_batch_size,
                    leader_rank=leader_rank,
                )
                if dist_enabled:
                    local_updated_root_nodes = self._distribute_prompt_nodes_to_ranks(
                        processed_root_nodes=processed_root_nodes,
                        full_batch_data=full_batch_data,
                        sample_per_rank_size=sample_per_rank_size,
                        leader_rank=leader_rank,
                    )
                else:
                    local_updated_root_nodes = processed_root_nodes
            else:  # local rollout
                batch_data = create_training_batch(
                    rollout=self.rollout,
                    root_nodes=batch_root_nodes,
                    num_turns=num_turns,
                    responses_per_turn=responses_per_turn,
                    reward_function=self.reward_function,
                    enable_thinking=self.enable_thinking,
                    propagation_gamma=self.propagation_gamma,
                    reward_batch_limit=self.reward_batch_limit,
                    **kwargs,
                )
                if self.rank == 0:
                    global_batch_for_logging = batch_data

            # Check batch_data length
            real_batch_size = len(batch_data)

            if not batch_data:
                continue

            # Log rollout history (only on rank 0)
            if self.log_rollout_history and self.sample_rollout_step is not None and self.global_step % self.sample_rollout_step == 0 and self.rank == 0:
                if local_updated_root_nodes:
                    # Log rollout results from updated_root_nodes
                    # Each root_node contains children nodes (rollout branches) with rewards
                    for root_node in local_updated_root_nodes:
                        if root_node and root_node.children:
                            self._log_rollout_conversation(
                                root_node, self.global_step
                            )

            # Log reward details (only on rank 0)
            if self.rank == 0:
                reward_log_batch = global_batch_for_logging or batch_data
                self._log_reward_details(reward_log_batch, self.global_step)

            # Calculate rewards
            rewards = [item["reward"] for item in batch_data]
            epoch_rewards.extend(rewards)            
            # Prepare training batch
            training_batch = self.data_collator(batch_data, enable_thinking=self.enable_thinking)
            group_reward_means, group_reward_stds = self._compute_group_reward_statistics(
                training_batch["rewards"], training_batch["group_ids"]
            )
            training_batch["group_reward_means"] = group_reward_means
            training_batch["group_reward_stds"] = group_reward_stds
            
            # Mock mode: only check data, skip training
            # Set mock_mode=True to enable data inspection only
            mock_mode = getattr(self, 'mock_mode', False)
            if mock_mode:
                if self.rank == 0:
                    self.console_logger.info("=" * 80)
                    self.console_logger.info(f"[MOCK MODE] Step {self.global_step}: Data Inspection Only")
                    self.console_logger.info("=" * 80)
                    
                    # Check batch_data
                    self.console_logger.info(f"batch_data length: {len(batch_data)}")
                    if batch_data:
                        sample_item = batch_data[0]
                        self.console_logger.info(f"batch_data[0] keys: {list(sample_item.keys())}")
                        for key, value in sample_item.items():
                            if isinstance(value, (list, tuple)):
                                self.console_logger.info(f"  {key}: {type(value).__name__} of length {len(value)}")
                                if value and isinstance(value[0], str):
                                    self.console_logger.info(f"    First item (first 100 chars): {value[0][:100]}")
                            elif isinstance(value, (int, float)):
                                self.console_logger.info(f"  {key}: {value}")
                            else:
                                self.console_logger.info(f"  {key}: {type(value).__name__}")
                    
                    # Check training_batch
                    self.console_logger.info(f"\ntraining_batch keys: {list(training_batch.keys())}")
                    for key, value in training_batch.items():
                        if isinstance(value, torch.Tensor):
                            self.console_logger.info(f"  {key}: Tensor shape={value.shape}, dtype={value.dtype}, device={value.device}")
                            if value.numel() > 0:
                                if value.dtype in (torch.float32, torch.float16, torch.bfloat16):
                                    self.console_logger.info(f"    min={value.min().item():.4f}, max={value.max().item():.4f}, mean={value.mean().item():.4f}")
                                elif value.dtype in (torch.int64, torch.int32, torch.int16, torch.int8):
                                    self.console_logger.info(f"    min={value.min().item()}, max={value.max().item()}, unique_values={torch.unique(value).numel()}")
                        elif isinstance(value, (list, tuple)):
                            self.console_logger.info(f"  {key}: {type(value).__name__} of length {len(value)}")
                        else:
                            self.console_logger.info(f"  {key}: {type(value).__name__} = {value}")
                    
                    # Check rewards
                    rewards = [item["reward"] for item in batch_data]
                    self.console_logger.info(f"\nRewards: count={len(rewards)}, mean={np.mean(rewards):.4f}, std={np.std(rewards):.4f}")
                    self.console_logger.info(f"  min={np.min(rewards):.4f}, max={np.max(rewards):.4f}")
                    self.console_logger.info("=" * 80)
                
                # Skip training and continue to next batch
                continue
            
            # Move to GPU
            for key in training_batch:
                if isinstance(training_batch[key], torch.Tensor):
                    training_batch[key] = training_batch[key].to(
                        self.policy_model.device
                    )

            # Compute old logprobs for each response
            old_logprobs = None
            completion_masks = None
            old_entropies = None
            with torch.no_grad():
                # due to purning in rollout, old_logprobs is obtained after rollout 
                if self.compute_entropy:
                    old_logprobs, completion_masks, old_entropies = self.policy_model.get_logprobs(
                        input_ids=training_batch["input_ids"],
                        attention_mask=training_batch["attention_mask"],
                        labels=training_batch["labels"],
                        return_completion_masks=True,
                        compute_entropy=True,
                    )
                else:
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
                # Compute response-only logprobs for current policy
                # if grpo_iterations == 1, old_logprobs is the same as current_logprobs
                # current_logprobs should not be detached
                self.deepspeed_engine.zero_grad()

                if self.compute_entropy:
                    current_logprobs, current_entropies = self.policy_model.get_logprobs(
                        input_ids=training_batch["input_ids"],
                        attention_mask=training_batch["attention_mask"],
                        labels=training_batch["labels"],
                        compute_entropy=True,
                    )
                else:
                    current_logprobs = self.policy_model.get_logprobs(
                        input_ids=training_batch["input_ids"],
                        attention_mask=training_batch["attention_mask"],
                        labels=training_batch["labels"],
                    )
                    current_entropies = None

                # Calculate GRPO loss (step 11: Update policy model by maximizing GRPO objective)
                loss_outputs = self.grpo_loss(
                    logprobs=current_logprobs,
                    old_logprobs=old_logprobs,
                    rewards=training_batch["rewards"],
                    group_ids=training_batch["group_ids"],
                    group_reward_means=training_batch["group_reward_means"],
                    group_reward_stds=training_batch["group_reward_stds"],
                    ref_logprobs=ref_logprobs,
                    completion_masks=completion_masks,
                    kl_coef=kl_coef,
                    clip_coef=clip_coef,
                )

                loss = loss_outputs["loss"]
                # torch.cuda.synchronize()
                # torch.cuda.reset_peak_memory_stats()

                # Backward pass
                self.policy_model.backward(loss)
                # Update parameters
                self.policy_model.step()

                # torch.cuda.synchronize()
                # print("step peak MB:",torch.cuda.max_memory_allocated()/1024**2)

            # Record metrics
            epoch_losses.append(loss.item())
            epoch_policy_losses.append(loss_outputs["policy_loss"].item())
            epoch_kl_losses.append(loss_outputs["kl_loss"].item())

            # Calculate average entropy if computed
            avg_entropy = None
            if self.compute_entropy and current_entropies is not None:
                # current_entropies is now a list of tensors (one per sample, no padding)
                # Calculate mean entropy per response, then average across all responses
                if isinstance(current_entropies, list) and len(current_entropies) > 0:
                    # Each element is a tensor with entropy values for one sample
                    response_entropies = [ent.mean().item() for ent in current_entropies if ent.numel() > 0]
                    if response_entropies:
                        avg_entropy = float(sum(response_entropies) / len(response_entropies))
                else:
                    # Fallback for old format (tensor with padding)
                    if completion_masks is not None:
                        # Use completion_masks to mask out padding
                        masked_entropies = current_entropies * completion_masks.to(current_entropies.dtype)
                        # Sum entropy for each response and divide by number of valid tokens
                        valid_token_counts = completion_masks.sum(dim=1, keepdim=True)
                        valid_token_counts = torch.clamp(valid_token_counts, min=1)  # Avoid division by zero
                        response_entropies = masked_entropies.sum(dim=1) / valid_token_counts.squeeze(1)
                        avg_entropy = float(response_entropies.mean().item())
                    else:
                        # Fallback: just take mean of all non-zero values
                        non_zero_mask = current_entropies > 0
                        if non_zero_mask.any():
                            avg_entropy = float(current_entropies[non_zero_mask].mean().item())

            self.global_step += 1

            # Update progress bar (only on rank 0)
            if self.rank == 0 and hasattr(progress_bar, 'set_postfix'):
                progress_dict = {
                    "loss": f"{loss.item():.4f}",
                    "reward": f"{np.mean(rewards):.3f}",
                    "kl": f"{loss_outputs['kl_loss'].item():.4f}",
                }
                if avg_entropy is not None:
                    progress_dict["entropy"] = f"{avg_entropy:.3f}"
                progress_bar.set_postfix(progress_dict)

            # Log training step (only on rank 0)
            if self.global_step % self.logging_steps == 0 and self.rank == 0:
                self._log_training_step(loss_outputs, rewards, avg_entropy=avg_entropy)
            

            # Save checkpoint every save_steps
            # For ZeRO-3, all ranks must participate (handled in _save_checkpoint)
            # For non-ZeRO-3, only rank 0 saves (handled in _should_save_on_this_rank)
            if self.global_step % self.save_steps == 0:
                checkpoint_tag = f"step_{self.global_step}"
                self._save_checkpoint(tag=checkpoint_tag)
                if self.rank == 0:
                    self.console_logger.info(f"Model saved at step {self.global_step}")

            # Clean up GPU memory after each batch
            del batch_data, training_batch, old_logprobs, current_logprobs, loss_outputs
            if ref_logprobs is not None:
                del ref_logprobs
            
            # Force garbage collection and GPU cache cleanup
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Aggregate metrics across ranks to compute global averages
        avg_loss_local = float(np.mean(epoch_losses)) if len(epoch_losses) > 0 else 0.0
        avg_reward_local = float(np.mean(epoch_rewards)) if len(epoch_rewards) > 0 else 0.0
        avg_policy_loss_local = float(np.mean(epoch_policy_losses)) if len(epoch_policy_losses) > 0 else 0.0
        avg_kl_loss_local = float(np.mean(epoch_kl_losses)) if len(epoch_kl_losses) > 0 else 0.0

        # Use sum-and-count to avoid bias if ranks have different numbers of steps/samples
        loss_sum_local = float(np.sum(epoch_losses)) if len(epoch_losses) > 0 else 0.0
        loss_count_local = float(len(epoch_losses))
        reward_sum_local = float(np.sum(epoch_rewards)) if len(epoch_rewards) > 0 else 0.0
        reward_count_local = float(len(epoch_rewards))
        policy_sum_local = float(np.sum(epoch_policy_losses)) if len(epoch_policy_losses) > 0 else 0.0
        policy_count_local = float(len(epoch_policy_losses))
        kl_sum_local = float(np.sum(epoch_kl_losses)) if len(epoch_kl_losses) > 0 else 0.0
        kl_count_local = float(len(epoch_kl_losses))
        num_samples_local = float(len(train_nodes))

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            device = self.policy_model.device if torch.cuda.is_available() else torch.device("cpu")
            metrics_tensor = torch.tensor(
                [
                    loss_sum_local,
                    loss_count_local,
                    reward_sum_local,
                    reward_count_local,
                    policy_sum_local,
                    policy_count_local,
                    kl_sum_local,
                    kl_count_local,
                    num_samples_local,
                ],
                dtype=torch.float64,
                device=device,
            )
            torch.distributed.all_reduce(metrics_tensor, op=torch.distributed.ReduceOp.SUM)
            (
                loss_sum,
                loss_count,
                reward_sum,
                reward_count,
                policy_sum,
                policy_count,
                kl_sum,
                kl_count,
                num_samples_total,
            ) = metrics_tensor.tolist()

            avg_loss = float(loss_sum / loss_count) if loss_count > 0 else 0.0
            avg_reward = float(reward_sum / reward_count) if reward_count > 0 else 0.0
            avg_policy_loss = float(policy_sum / policy_count) if policy_count > 0 else 0.0
            avg_kl_loss = float(kl_sum / kl_count) if kl_count > 0 else 0.0
            num_samples = int(num_samples_total)
        else:
            avg_loss = avg_loss_local
            avg_reward = avg_reward_local
            avg_policy_loss = avg_policy_loss_local
            avg_kl_loss = avg_kl_loss_local
            num_samples = int(num_samples_local)
        # # 3) 导出快照（pickle 文件）
        # # 3) 拿到内存快照（Python对象，不落盘）
        # snap = torch.cuda.memory._snapshot()

        # # 4) 渲染“时间线”HTML（含交互，数据内嵌，单文件可分享）
        # html = mv.trace_plot(snap, plot_segments=False)   # 或 True 显示按 segment 的视图
        # zero_stage = self.deepspeed_config.get('zero_optimization', {}).get('stage', 0)
        # with open(f"zero:{zero_stage}_step:{self.global_step}_mem_timeline.html", "w", encoding="utf-8") as f:
        #     f.write(html)

        # print(f"saved: zero:{zero_stage}_step:{self.global_step}_mem_timeline.html")
        return {
            "avg_loss": avg_loss,
            "avg_reward": avg_reward,
            "avg_policy_loss": avg_policy_loss,
            "avg_kl_loss": avg_kl_loss,
            "num_samples": num_samples,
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
            "eval_avg_reward": np.mean(eval_rewards),
            "eval_std_reward": np.std(eval_rewards),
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
        self, loss_outputs: Dict[str, torch.Tensor], rewards: List[float], avg_entropy: Optional[float] = None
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
        
        # Add entropy if computed - this will be logged to MLflow and shown as a curve in UI
        if avg_entropy is not None:
            log_data["policy_avg_entropy"] = avg_entropy

        if self.logger.enabled:
            self.logger.log_metrics(log_data, step=self.global_step)

        log_msg = (
            f"Step {self.global_step}: Loss={log_data['loss']:.4f}, "
            f"Reward={log_data['avg_reward']:.3f}, KL={log_data['kl_loss']:.4f}, "
            f"LR={log_data['lr']:.6e}"
        )
        if avg_entropy is not None:
            log_msg += f", Entropy={avg_entropy:.4f}"
        self.console_logger.info(log_msg)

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

    def _is_zero3(self) -> bool:
        """Check if ZeRO-3 is enabled"""
        if not self.deepspeed_config:
            return False
        zero_stage = self.deepspeed_config.get('zero_optimization', {}).get('stage', 0)
        return zero_stage == 3
    
    def _should_save_on_this_rank(self) -> bool:
        """Check if save operation should be called on this rank.
        
        For ZeRO-3, all ranks must participate in save_model (for parameter gathering),
        but only rank 0 actually saves files.
        For non-ZeRO-3, only rank 0 saves.
        """
        if self._is_zero3():
            # ZeRO-3: All ranks must participate (gathering happens in save_model)
            return True
        else:
            # Non-ZeRO-3: Only rank 0 saves
            return self.rank == 0

    def _save_checkpoint(self, tag: str = "latest") -> None:
        """Save model bin file only (no checkpoint, optimizer state, etc.)"""
        # For ZeRO-3, all ranks must call this, but save_model handles the actual saving logic
        if not self._should_save_on_this_rank():
            return

        checkpoint_dir = os.path.join(self.output_dir, "checkpoints")
        checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_{tag}")
        if self.rank == 0:
            os.makedirs(checkpoint_path, exist_ok=True)
        
        # Only save model bin file (no DeepSpeed checkpoint, no training state, etc.)
        # save_model handles ZeRO-3 gathering internally
        self.policy_model.save_model(checkpoint_path)
        
        if self.rank == 0:
            self.console_logger.info(f"Model saved: {tag}")

    def _save_best_model(self) -> None:
        """Save best model with logging"""
        # For ZeRO-3, all ranks must call this, but save_model handles the actual saving logic
        if not self._should_save_on_this_rank():
            return

        best_model_dir = os.path.join(self.output_dir, "best_model")
        if self.rank == 0:
            os.makedirs(best_model_dir, exist_ok=True)
        
        self.policy_model.save_model(best_model_dir)

        # Skip MLflow model logging to avoid uploading large model files each epoch
        if self.logger.enabled and self.rank == 0:
            self.logger.log_artifact(best_model_dir, "best_model")

        if self.rank == 0:
            self.console_logger.info(f"Best model saved (reward: {self.best_reward:.4f})")

    def _save_epoch_model(self, epoch: int) -> None:
        """Save model for each epoch with logging"""
        # For ZeRO-3, all ranks must call this, but save_model handles the actual saving logic
        if not self._should_save_on_this_rank():
            return

        epoch_model_dir = os.path.join(self.output_dir, f"epoch_{epoch + 1}")
        if self.rank == 0:
            os.makedirs(epoch_model_dir, exist_ok=True)
        
        self.policy_model.save_model(epoch_model_dir)
        
        if self.rank == 0:
            self.console_logger.info(f"Epoch {epoch + 1} model saved to {epoch_model_dir}")

    def _save_final_model(self) -> None:
        """Save final model and artifacts"""
        # For ZeRO-3, all ranks must call this, but save_model handles the actual saving logic
        if not self._should_save_on_this_rank():
            return

        final_model_dir = os.path.join(self.output_dir, "final_model")
        if self.rank == 0:
            os.makedirs(final_model_dir, exist_ok=True)
        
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

        if self.rank == 0:
            self.console_logger.info(f"Final model and training history saved to: {self.output_dir}")

    def _log_final_artifacts(self) -> None:
        """Log final artifacts to MLflow"""
        # final_model_dir = os.path.join(self.output_dir, "final_model")
        # if self.logger.enabled and os.path.exists(final_model_dir):
            # self.logger.log_artifact(final_model_dir, "final_model")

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
