"""Progressive Curriculum Learning Trainer for multi-round dialogue training."""

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from rollouts.dialogue_node import DialogueNode
from training.early_stopping import EarlyStopping
from training.logger import ConsoleLogger


class CurriculumScheduler:
    """Scheduler for managing progressive curriculum learning rounds."""
    
    def __init__(
        self,
        max_rounds: int = 5,
        min_round_reward: float = 0.5,
        round_improvement_threshold: float = 0.01,
        round_improvement_window: int = 3,
    ):
        """Initialize curriculum scheduler.
        
        Args:
            max_rounds: Maximum number of curriculum rounds
            min_round_reward: Minimum reward to continue to next round
            round_improvement_threshold: Minimum improvement between rounds
            round_improvement_window: Window for checking round-to-round improvement
        """
        self.max_rounds = max_rounds
        self.min_round_reward = min_round_reward
        self.round_improvement_threshold = round_improvement_threshold
        self.round_improvement_window = round_improvement_window
        
        self.current_round = 0
        self.round_metrics = []
        self.round_best_rewards = []
    
    def start_round(self, round_idx: int):
        """Start a new training round."""
        self.current_round = round_idx
    
    def end_round(self, metrics: Dict[str, Any]):
        """Record metrics for the completed round."""
        self.round_metrics.append(metrics)
        self.round_best_rewards.append(metrics.get('best_reward', 0.0))
    
    def should_stop_curriculum(self) -> Tuple[bool, str]:
        """Check if curriculum training should stop.
        
        Returns:
            Tuple of (should_stop, reason)
        """
        # Check max rounds
        if self.current_round >= self.max_rounds:
            return True, f"Reached max curriculum rounds ({self.max_rounds})"
        
        # Check if current round reward is too low
        if self.round_best_rewards:
            current_reward = self.round_best_rewards[-1]
            if current_reward < self.min_round_reward:
                return True, f"Round reward too low ({current_reward:.4f} < {self.min_round_reward})"
        
        # Check if recent rounds show no improvement
        if len(self.round_best_rewards) >= self.round_improvement_window:
            recent = self.round_best_rewards[-self.round_improvement_window:]
            improvement = max(recent) - min(recent)
            if improvement < self.round_improvement_threshold:
                return True, (
                    f"No improvement in recent {self.round_improvement_window} rounds "
                    f"(improvement={improvement:.4f} < {self.round_improvement_threshold})"
                )
        
        return False, ""
    
    def get_stats(self) -> Dict[str, Any]:
        """Get curriculum statistics."""
        return {
            "current_round": self.current_round,
            "total_rounds_completed": len(self.round_metrics),
            "round_best_rewards": self.round_best_rewards,
            "overall_best_reward": max(self.round_best_rewards) if self.round_best_rewards else 0.0,
        }


class ProgressiveCurriculumTrainer:
    """Progressive curriculum trainer for multi-round dialogue learning."""
    
    def __init__(
        self,
        trainer,  # GRPOTrainer instance
        rollout,
        output_dir: str,
        console_logger: Optional[ConsoleLogger] = None,
        rank: int = 0,
    ):
        """Initialize progressive curriculum trainer.
        
        Args:
            trainer: Base trainer instance (GRPOTrainer)
            rollout: Rollout instance for generating dialogues
            output_dir: Output directory for intermediate data
            console_logger: Console logger
        """
        self.trainer = trainer
        self.rollout = rollout
        self.output_dir = Path(output_dir)
        self.console_logger = console_logger or ConsoleLogger("Curriculum")
        self.rank = rank
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir = self.output_dir / "curriculum_data"
        self.data_dir.mkdir(exist_ok=True)
    
    def train_progressive(
        self,
        initial_root_nodes: List[DialogueNode],
        max_curriculum_rounds: int = 5,
        num_turns_per_round: int = 1,
        responses_per_turn: int = 2,
        batch_size: int = 4,
        kl_coef: float = 0.1,
        clip_coef: float = 0.2,
        # Early stopping for each round
        max_steps_per_round: Optional[int] = None,
        early_stopping_patience: Optional[int] = None,
        early_stopping_threshold: float = 0.01,
        reward_convergence_window: int = 5,
        # Curriculum-level stopping
        min_round_reward: float = 0.5,
        round_improvement_threshold: float = 0.01,
        round_improvement_window: int = 3,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Execute progressive curriculum learning.
        
        Args:
            initial_root_nodes: Initial training data (from scenarios)
            max_curriculum_rounds: Maximum number of curriculum rounds
            num_turns_per_round: Number of dialogue turns to train per round
            responses_per_turn: Number of responses per turn
            batch_size: Batch size
            kl_coef: KL coefficient
            clip_coef: Clipping coefficient
            max_steps_per_round: Max training steps per round
            early_stopping_patience: Early stopping patience per round
            early_stopping_threshold: Early stopping threshold
            reward_convergence_window: Reward convergence window
            min_round_reward: Minimum reward to continue curriculum
            round_improvement_threshold: Minimum improvement between rounds
            round_improvement_window: Window for round improvement check
            **kwargs: Additional arguments
            
        Returns:
            Dictionary with curriculum training results
        """
        self.console_logger.info("="*60)
        self.console_logger.info("Starting Progressive Curriculum Learning")
        self.console_logger.info("="*60)
        self.console_logger.info(f"Max curriculum rounds: {max_curriculum_rounds}")
        self.console_logger.info(f"Turns per round: {num_turns_per_round}")
        self.console_logger.info(f"Initial training samples: {len(initial_root_nodes)}")
        
        # Initialize curriculum scheduler
        scheduler = CurriculumScheduler(
            max_rounds=max_curriculum_rounds,
            min_round_reward=min_round_reward,
            round_improvement_threshold=round_improvement_threshold,
            round_improvement_window=round_improvement_window,
        )
        
        curriculum_start_time = time.time()
        current_root_nodes = initial_root_nodes
        
        # Progressive training loop
        for round_idx in range(1, max_curriculum_rounds + 1):
            scheduler.start_round(round_idx)
            
            self.console_logger.info("\n" + "="*60)
            self.console_logger.info(f"Curriculum Round {round_idx}/{max_curriculum_rounds}")
            self.console_logger.info("="*60)
            
            # Train current round
            round_metrics = self._train_single_round(
                round_idx=round_idx,
                root_nodes=current_root_nodes,
                num_turns=num_turns_per_round,
                responses_per_turn=responses_per_turn,
                batch_size=batch_size,
                kl_coef=kl_coef,
                clip_coef=clip_coef,
                max_train_steps=max_steps_per_round,
                early_stopping_patience=early_stopping_patience,
                early_stopping_threshold=early_stopping_threshold,
                reward_convergence_window=reward_convergence_window,
                **kwargs,
            )
            
            # Record round metrics
            scheduler.end_round(round_metrics)
            
            self.console_logger.info(f"\nRound {round_idx} completed:")
            self.console_logger.info(f"  Best reward: {round_metrics['best_reward']:.4f}")
            self.console_logger.info(f"  Training time: {round_metrics['training_time']:.2f}s")
            
            # Check if curriculum should stop
            should_stop, stop_reason = scheduler.should_stop_curriculum()
            if should_stop:
                self.console_logger.info(f"\n课程学习提前停止: {stop_reason}")
                break
            
            # Generate data for next round
            next_round_nodes: List[DialogueNode] = []
            is_dist = torch.distributed.is_available() and torch.distributed.is_initialized()
            use_rank0_rollout = is_dist and getattr(self.trainer, "rollout_use_vllm", False)

            self.console_logger.info(f"\nGenerating data for round {round_idx + 1}...")
            if use_rank0_rollout:
                leader_rank = 0
                world_size = torch.distributed.get_world_size()

                # Gather current roots from all ranks to leader
                gathered_lists = [None for _ in range(world_size)]
                torch.distributed.all_gather_object(gathered_lists, current_root_nodes)

                # Gather per-rank sizes for later splitting
                sizes_list = [None for _ in range(world_size)]
                torch.distributed.all_gather_object(sizes_list, [len(current_root_nodes)])

                if self.rank == leader_rank:
                    combined_root_nodes: List[DialogueNode] = []
                    local_sizes: List[int] = []
                    for lst, size_val in zip(gathered_lists, sizes_list):
                        if lst:
                            combined_root_nodes.extend(lst)
                        local_sizes.append(size_val[0] if (size_val and len(size_val) > 0) else 0)

                    # Generate once on leader
                    combined_next_round_nodes = self._generate_next_round_data(
                        current_root_nodes=combined_root_nodes,
                        round_idx=round_idx,
                        num_turns=2,
                        responses_per_turn=1,
                    )

                    # Split results according to original per-rank sizes (best-effort)
                    scattered_lists: List[List[DialogueNode]] = []
                    start_idx = 0
                    for size in local_sizes:
                        end_idx = min(start_idx + size, len(combined_next_round_nodes))
                        scattered_lists.append(combined_next_round_nodes[start_idx:end_idx])
                        start_idx = end_idx
                    # Append any leftover to the last rank's list
                    if scattered_lists and start_idx < len(combined_next_round_nodes):
                        scattered_lists[-1].extend(combined_next_round_nodes[start_idx:])
                else:
                    scattered_lists = [None for _ in range(world_size)]

                # Ensure leader finishes generation before scatter
                torch.distributed.barrier()

                # Scatter per-rank next-round nodes
                local_nodes = [None]
                torch.distributed.scatter_object_list(local_nodes, scattered_lists, src=leader_rank)
                next_round_nodes = local_nodes[0] if local_nodes[0] is not None else []
            else:
                # Non-distributed or rollout available on every rank
                next_round_nodes = self._generate_next_round_data(
                    current_root_nodes=current_root_nodes,
                    round_idx=round_idx,
                    num_turns=2,
                    # TODO Take it as a parameter for args
                    responses_per_turn=1
                )

            # In distributed mode, collectively decide whether to stop if any rank has no data
            if is_dist:
                torch.distributed.barrier()

                device = (
                    torch.device('cuda', torch.cuda.current_device())
                    if torch.cuda.is_available()
                    else torch.device('cpu')
                )
                has_data_local = 1 if len(next_round_nodes) > 0 else 0
                has_data_tensor = torch.tensor([has_data_local], dtype=torch.int32, device=device)
                torch.distributed.all_reduce(has_data_tensor, op=torch.distributed.ReduceOp.SUM)
                world_size = torch.distributed.get_world_size()
                all_have_data = int(has_data_tensor.item()) == world_size
                if not all_have_data:
                    self.console_logger.info("有进程无法生成下一轮数据，停止课程学习")
                    break
                # Optionally save next-round data for debugging on rank 0 only
                if self.rank == 0 and next_round_nodes:
                    self._save_round_data(next_round_nodes, round_idx + 1)
            else:
                if not next_round_nodes:
                    self.console_logger.info("无法生成下一轮数据，停止课程学习")
                    break
                # Optionally save in single-process mode
                self._save_round_data(next_round_nodes, round_idx + 1)

            # Use generated data for next round
            current_root_nodes = next_round_nodes
        
        curriculum_total_time = time.time() - curriculum_start_time
        
        self.console_logger.info("\n" + "="*60)
        self.console_logger.info("Progressive Curriculum Learning Completed!")
        self.console_logger.info("="*60)
        
        curriculum_stats = scheduler.get_stats()
        self.console_logger.info(f"Total rounds completed: {curriculum_stats['total_rounds_completed']}")
        self.console_logger.info(f"Overall best reward: {curriculum_stats['overall_best_reward']:.4f}")
        self.console_logger.info(f"Total curriculum time: {curriculum_total_time:.2f}s")
        
        return {
            "curriculum_stats": curriculum_stats,
            "total_time": curriculum_total_time,
            "round_metrics": scheduler.round_metrics,
        }
    
    def _train_single_round(
        self,
        round_idx: int,
        root_nodes: List[DialogueNode],
        num_turns: int,
        responses_per_turn: int,
        batch_size: int,
        kl_coef: float,
        clip_coef: float,
        max_train_steps: Optional[int],
        early_stopping_patience: Optional[int],
        early_stopping_threshold: float,
        reward_convergence_window: int,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Train a single curriculum round.
        
        Returns:
            Dictionary with round training metrics
        """
        round_start_time = time.time()
        
        # Calculate num_epochs based on max_steps if not provided
        # Use a large number if max_steps is set (early stopping will handle it)
        # Pop to avoid passing duplicate 'num_epochs' to trainer.train via **kwargs
        num_epochs = kwargs.pop('num_epochs', 100 if max_train_steps else 10)
        
        # Train using the base trainer
        training_results = self.trainer.train(
            train_root_nodes=root_nodes,
            num_epochs=num_epochs,
            num_turns=num_turns,
            responses_per_turn=responses_per_turn,
            batch_size=batch_size,
            kl_coef=kl_coef,
            clip_coef=clip_coef,
            max_train_steps=max_train_steps,
            early_stopping_patience=early_stopping_patience,
            early_stopping_threshold=early_stopping_threshold,
            reward_convergence_window=reward_convergence_window,
            do_evaluation=False,  # No separate eval set in curriculum mode
            **kwargs,
        )
        
        # Synchronize best_reward across ranks (rank 0 holds the authoritative value)
        local_best_reward = float(training_results.get('best_reward', float('-inf')))
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            device = (
                torch.device('cuda', torch.cuda.current_device())
                if torch.cuda.is_available()
                else torch.device('cpu')
            )
            best_reward_tensor = torch.tensor([local_best_reward], dtype=torch.float32, device=device)
            # Broadcast rank 0's best_reward to all ranks
            torch.distributed.broadcast(best_reward_tensor, src=0)
            local_best_reward = float(best_reward_tensor.item())
        # Ensure training_results carries the synchronized best_reward
        training_results['best_reward'] = local_best_reward
        
        round_time = time.time() - round_start_time
        
        return {
            "round": round_idx,
            "best_reward": local_best_reward,
            "training_time": round_time,
            "training_results": training_results,
        }
    
    def _generate_next_round_data(
        self,
        current_root_nodes: List[DialogueNode],
        round_idx: int,
        num_turns: int = 1,
        responses_per_turn: int = 1,
    ) -> List[DialogueNode]:
        """Generate training data for the next round by extending current dialogues.
        
        Args:
            current_root_nodes: Current round's root nodes
            round_idx: Current round index
            num_turns: Number of turns to extend
            responses_per_turn: Responses per turn
            
        Returns:
            List of extended dialogue nodes for next round
        """
        next_round_nodes = []
        
        self.console_logger.info(f"  Extending {len(current_root_nodes)} dialogues...")
        for root_node in current_root_nodes:
            stack = [root_node]
            while stack:
                current = stack.pop()
                # Filter out is_gen children
                current.children = [child for child in current.children if not child.is_gen]
                # Add remaining children to stack for processing
                stack.extend(current.children)
        
        for idx, root_node in enumerate(current_root_nodes):
            try:
                # Execute rollout to extend the dialogue
                extended_root, _ = self.rollout.rollout(
                    root_node=root_node,
                    num_turns=num_turns,
                    responses_per_turn=responses_per_turn,
                    is_gen=False,
                    return_last_user=True,
                )
                
                # Get the leaf nodes as starting points for next round
                leaf_nodes = extended_root.get_leaf_nodes()
                
                if leaf_nodes:
                    # For next round, we want to start from the deepest points
                    # Select the best leaf node (or just take the first one)
                    # You could add scoring logic here
                    next_round_nodes.append(leaf_nodes[0])
                else:
                    # If no leaves, use the extended root
                    next_round_nodes.append(extended_root)
                    
            except Exception as e:
                self.console_logger.error(f"  Failed to extend dialogue {idx}: {e}")
                continue
        
        self.console_logger.info(f"  Generated {len(next_round_nodes)} dialogues for next round")
        
        return next_round_nodes
    
    def _save_round_data(self, root_nodes: List[DialogueNode], round_idx: int):
        """Save round data to JSONL file.
        
        Args:
            root_nodes: Root nodes to save
            round_idx: Round index
        """
        output_path = self.data_dir / f"round_{round_idx}_data.jsonl"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            for node in root_nodes:
                # Get conversation history
                history = node.get_conversation_history()
                
                # Extract system messages from root metadata
                metadata = node.metadata or {}
                
                data = {
                    "conversation_history": history,
                    "system_messages_assistant": metadata.get("system_messages_assistant", []),
                    "system_messages_user": metadata.get("system_messages_user", []),
                    "metadata": {
                        "round": round_idx,
                        "scenario_id": metadata.get("scenario_id", f"round_{round_idx}"),
                    }
                }
                
                f.write(json.dumps(data, ensure_ascii=False) + '\n')
        
        self.console_logger.info(f"  Saved round {round_idx} data to {output_path}")

    # Deprecated: we no longer reload next-round nodes from disk in distributed mode.
    # Kept for compatibility, but unused.
    def _load_round_data(self, round_idx: int) -> List[DialogueNode]:
        return []

