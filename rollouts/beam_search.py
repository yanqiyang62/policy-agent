"""Beam search implementation for dialogue rollout.

Note:
- This implementation requires a user-provided score_function for true beam behavior.
- If no score_function is provided, it falls back to standard tree traversal
  (BFS-like, no ranking), optionally capped by beam_width.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional, Tuple

from .base import BaseRollout, ModelInterface, TerminationCondition, MaxDepthTermination
from .dialogue_node import DialogueNode


class BeamSearchRollout(BaseRollout):
    """Beam search rollout implementation.

    Maintains a fixed-size beam of the most promising dialogue branches.
    At each step, expands all nodes in the current beam and keeps the
    top-scoring candidates for the next beam.
    """

    def __init__(
        self,
        policy_model: ModelInterface,
        actor_model: Optional[ModelInterface] = None,
        termination_conditions: Optional[List[TerminationCondition]] = None,
        beam_width: int = 4,
        generation_config: Optional[Dict[str, Any]] = None,
        rollout_sampling: bool = False,
        expand_all_nodes: bool = True,
        score_function: Optional[callable] = None,
        use_actor_for_assistant: bool = False,
    ):
        """Initialize beam search rollout.

        Args:
            policy_model: Model being trained
            actor_model: Model for generating responses
            termination_conditions: Conditions to stop search
            beam_width: Number of beams to maintain
            generation_config: Generation parameters
            expand_all_nodes: If True, expand all beam nodes; if False, expand one at a time
            score_function: Custom function to score nodes (node -> float)
        """
        super().__init__(
            policy_model=policy_model,
            actor_model=actor_model,
            termination_conditions=termination_conditions,
            max_width=beam_width,
            generation_config=generation_config,
            use_actor_for_assistant=use_actor_for_assistant,
        )

        self.rollout_sampling = rollout_sampling
        self.beam_width = beam_width
        self.expand_all_nodes = expand_all_nodes
        # Do not provide a default score function; require user implementation for beam.
        # When None, we will fall back to BFS-like traversal without ranking.
        self.score_function = score_function

    def rollout(
        self,
        root_node: DialogueNode,
        num_turns: int = 3,
        responses_per_turn: int = 2,
        is_gen: bool = True,
        enable_thinking: bool = False,
        return_last_user: bool = False,
        **kwargs: Any,
    ) -> Tuple[DialogueNode, List[List[Dict[str, str]]]]:
        """Perform beam search rollout.

        Args:
            root_node: Starting dialogue node
            num_turns: Number of dialogue turns to simulate
            responses_per_turn: Number of responses to generate per node per turn
            **kwargs: Additional parameters passed to generation

        Returns:
            Tuple of (root_node, first_branch_histories)
        """
        # Optionally relax max-depth termination to ensure we can realize the requested num_turns
        # relative to the provided root depth. We temporarily raise MaxDepthTermination if needed
        # and restore it after rollout.
        original_max_depth = None
        max_depth_condition: Optional[MaxDepthTermination] = None
        for cond in self.termination_conditions:
            if isinstance(cond, MaxDepthTermination):
                max_depth_condition = cond
                original_max_depth = cond.max_depth
                break

        if max_depth_condition is not None:
            desired_depth = max(root_node.depth + num_turns, max_depth_condition.max_depth)
            max_depth_condition.max_depth = desired_depth
            if original_max_depth is not None and desired_depth > original_max_depth:
                print(
                    f"[BeamSearchRollout] Adjust MaxDepthTermination: "
                    f"original={original_max_depth} -> effective={desired_depth} "
                    f"(root_depth={root_node.depth}, num_turns={num_turns})"
                )

        # Initialize beam with root node
        current_beam = [root_node]
        if not return_last_user:
            # keep next role is assistant when num_turns is odd
            if root_node.role == "assistant" and num_turns%2 != 0:
                num_turns += 1
            elif root_node.role == "user" and num_turns%2 == 0:
                num_turns += 1
        # Perform beam search for specified number of turns
        for turn in range(num_turns):
            current_beam = self._expand_beam(
                current_beam, responses_per_turn=responses_per_turn, enable_thinking=enable_thinking, is_gen=is_gen, **kwargs
            )

            # Early termination if all nodes are terminal
            if all(node.is_terminal for node in current_beam):
                break

        # Get conversation histories from first branching point
        first_branch_histories = root_node.get_first_branch_histories(
            max_width=self.beam_width
        )

        # Verify achieved depth vs requested turns
        leaf_nodes = root_node.get_leaf_nodes()
        achieved_max_depth = max([n.depth for n in leaf_nodes], default=root_node.depth)
        achieved_turns = achieved_max_depth - root_node.depth
        target_depth = root_node.depth + num_turns
        effective_max_depth = (
            max_depth_condition.max_depth if max_depth_condition is not None else None
        )
        if achieved_turns < num_turns:
            print(
                f"[BeamSearchRollout][WARN] Depth shortfall: requested num_turns={num_turns} "
                f"(target_depth={target_depth}), achieved_turns={achieved_turns} "
                f"(achieved_max_depth={achieved_max_depth}). "
                f"original_max_depth={original_max_depth}, effective_max_depth={effective_max_depth}. "
                f"Possible early termination by max_depth or custom rules."
            )
        else:
            print(
                f"[BeamSearchRollout] Depth OK: requested num_turns={num_turns}, "
                f"achieved_turns={achieved_turns} (effective_max_depth={effective_max_depth})"
            )

        # Restore original max depth if it was modified
        if max_depth_condition is not None and original_max_depth is not None:
            max_depth_condition.max_depth = original_max_depth

        return root_node, first_branch_histories

    async def rollout_async(
        self,
        root_node: DialogueNode,
        num_turns: int = 3,
        responses_per_turn: int = 2,
        is_gen: bool = True,
        enable_thinking: bool = False,
        return_last_user: bool = False,
        **kwargs: Any,
    ) -> Tuple[DialogueNode, List[List[Dict[str, str]]]]:
        """Perform beam search rollout asynchronously with concurrent node expansion.

        Args:
            root_node: Starting dialogue node
            num_turns: Number of dialogue turns to simulate
            responses_per_turn: Number of responses to generate per node per turn
            **kwargs: Additional parameters passed to generation

        Returns:
            Tuple of (root_node, first_branch_histories)
        """
        # Optionally relax max-depth termination to ensure we can realize the requested num_turns
        # relative to the provided root depth. We temporarily raise MaxDepthTermination if needed
        # and restore it after rollout.
        original_max_depth = None
        max_depth_condition: Optional[MaxDepthTermination] = None
        for cond in self.termination_conditions:
            if isinstance(cond, MaxDepthTermination):
                max_depth_condition = cond
                original_max_depth = cond.max_depth
                break

        if max_depth_condition is not None:
            desired_depth = max(root_node.depth + num_turns, max_depth_condition.max_depth)
            max_depth_condition.max_depth = desired_depth
            if original_max_depth is not None and desired_depth > original_max_depth:
                print(
                    f"[BeamSearchRollout] Adjust MaxDepthTermination: "
                    f"original={original_max_depth} -> effective={desired_depth} "
                    f"(root_depth={root_node.depth}, num_turns={num_turns})"
                )

        # Initialize beam with root node
        current_beam = [root_node]
        if not return_last_user:
            # keep next role is assistant when num_turns is odd
            if root_node.role == "assistant" and num_turns%2 != 0:
                num_turns += 1
            elif root_node.role == "user" and num_turns%2 == 0:
                num_turns += 1
        # Perform beam search for specified number of turns
        for turn in range(num_turns):
            current_beam = await self._expand_beam_async(
                current_beam, responses_per_turn=responses_per_turn, enable_thinking=enable_thinking, is_gen=is_gen, **kwargs
            )

            # Early termination if all nodes are terminal
            if all(node.is_terminal for node in current_beam):
                break

        # Get conversation histories from first branching point
        first_branch_histories = root_node.get_first_branch_histories(
            max_width=self.beam_width
        )

        # Verify achieved depth vs requested turns
        leaf_nodes = root_node.get_leaf_nodes()
        achieved_max_depth = max([n.depth for n in leaf_nodes], default=root_node.depth)
        achieved_turns = achieved_max_depth - root_node.depth
        target_depth = root_node.depth + num_turns
        effective_max_depth = (
            max_depth_condition.max_depth if max_depth_condition is not None else None
        )
        if achieved_turns < num_turns:
            print(
                f"[BeamSearchRollout][WARN] Depth shortfall: requested num_turns={num_turns} "
                f"(target_depth={target_depth}), achieved_turns={achieved_turns} "
                f"(achieved_max_depth={achieved_max_depth}). "
                f"original_max_depth={original_max_depth}, effective_max_depth={effective_max_depth}. "
                f"Possible early termination by max_depth or custom rules."
            )
        else:
            print(
                f"[BeamSearchRollout] Depth OK: requested num_turns={num_turns}, "
                f"achieved_turns={achieved_turns} (effective_max_depth={effective_max_depth})"
            )

        # Restore original max depth if it was modified
        if max_depth_condition is not None and original_max_depth is not None:
            max_depth_condition.max_depth = original_max_depth

        return root_node, first_branch_histories

    async def rollout_batch_async(
        self,
        root_nodes: List[DialogueNode],
        num_turns: int = 1,
        responses_per_turn: int = 1,
        enable_thinking: bool = False,
        return_last_user: bool = False,
        **rollout_kwargs: Any,
    ) -> List[DialogueNode]:
        """Batch rollout: 并行expand所有root_nodes，层层异步gather，每轮collect全部children为下一层batch，持续num_turns或全terminal。每层最多beam_width节点。返回每个root做完rollout后完整扩展的root树。"""
        current_nodes = root_nodes
        # 当不要求最后一个为 user 时，保持下一步为 assistant 的角色一致性（与单例rollout逻辑一致）
        if current_nodes:
            if not return_last_user:
                if all(n.role == "assistant" for n in current_nodes) and num_turns % 2 != 0:
                    num_turns += 1
                elif all(n.role == "user" for n in current_nodes) and num_turns % 2 == 0:
                    num_turns += 1
        gen_kwargs = {}
        gen_kwargs.update(rollout_kwargs)
        gen_kwargs.pop("propagation_gamma")
        gen_kwargs.pop("reward_batch_limit")
        
        async def _expand_or_pass(node: DialogueNode) -> List[DialogueNode]:
            if node.is_terminal:
                return [node]
            # 如果当前是 assistant，下一个是 user，一个 node 只采样一个 user 回答
            # 如果当前是 user，下一个是 assistant，正常走（使用 responses_per_turn）
            num_responses = 1 if node.role == "assistant" else responses_per_turn
            return await self.expand_node_async(
                node,
                num_responses=num_responses,
                sampling=self.rollout_sampling,
                enable_thinking=enable_thinking,
                **gen_kwargs,
            )

        for _ in range(num_turns):
            tasks = [_expand_or_pass(node) for node in current_nodes]
            all_children = await asyncio.gather(*tasks, return_exceptions=False)
            next_nodes = [child for children in all_children for child in children]
            # 公平的 beam_width 控制：按父节点均匀分配
            if self.beam_width and len(next_nodes) > self.beam_width:
                max_total = self.beam_width
                selected: List[DialogueNode] = []
                parents_children: List[List[DialogueNode]] = all_children  # 与 current_nodes 对齐
                num_parents = len(parents_children)

                # 记录每个父节点已选取的子节点数量
                consumed = [0] * num_parents

                def take_from_parent(parent_idx: int) -> bool:
                    # 限制每个父节点最多选 responses_per_turn 个
                    cap = responses_per_turn
                    children_list = parents_children[parent_idx]
                    if consumed[parent_idx] < cap and consumed[parent_idx] < len(children_list):
                        selected.append(children_list[consumed[parent_idx]])
                        consumed[parent_idx] += 1
                        return True
                    return False

                if max_total >= num_parents:
                    # 第一轮：尽量确保每个父节点至少一个（若有）
                    for pid in range(num_parents):
                        if len(selected) >= max_total:
                            break
                        take_from_parent(pid)
                    # 剩余容量：轮转地从父节点再取，直到达到cap或无可取
                    remaining = max_total - len(selected)
                    made_progress = True
                    while remaining > 0 and made_progress:
                        made_progress = False
                        for pid in range(num_parents):
                            if remaining <= 0:
                                break
                            if take_from_parent(pid):
                                remaining -= 1
                                made_progress = True
                else:
                    # 容量少于父节点数：仅给前 max_total 个有孩子的父节点各取一个
                    for pid in range(num_parents):
                        if len(selected) >= max_total:
                            break
                        if take_from_parent(pid):
                            continue

                next_nodes = selected
            if not next_nodes or all(node.is_terminal for node in next_nodes):
                break
            current_nodes = next_nodes
        # 返回每个已完成树展开的root（即输入顺序的root_nodes本身）
        return root_nodes

    def _expand_beam(
        self, beam: List[DialogueNode], responses_per_turn: int = 2, enable_thinking: bool = False, **gen_kwargs: Any
    ) -> List[DialogueNode]:
        """Expand current beam and select top candidates for next beam.

        Args:
            beam: Current beam of nodes
            responses_per_turn: Responses to generate per node
            enable_thinking: Whether to enable thinking mode in chat template
            **gen_kwargs: Generation parameters

        Returns:
            New beam of top-scoring nodes
        """
        candidates = []

        # sampling mode, generate num_responses responses
        rollout_sampling = self.rollout_sampling
        # TODO: In fauture, we can use vllm to get all expanded nodes at once using batch generation not one by one
        for node in beam:
            # Skip terminal nodes
            if node.is_terminal:
                candidates.append(node)
                continue

            # Expand node
            children = self.expand_node(
                node,
                num_responses=responses_per_turn,
                sampling=rollout_sampling,
                enable_thinking=enable_thinking,
                **gen_kwargs,
            )

            # Add children as candidates
            for child in children:
                # Only compute scores when a score_function is provided
                if self.score_function is not None and children[0].role == "assistant":
                    child.score = self.score_function(child)
                candidates.append(child)

            # If no children were generated, keep the parent
            if not children:
                if self.score_function is not None and node.role == "assistant":
                    node.score = self.score_function(node)
                candidates.append(node)

        # Select next beam
        if self.score_function is None :
            # Fallback: BFS-like traversal (no ranking). Optionally cap by beam_width to avoid explosion.
            return candidates[: self.beam_width] if self.beam_width else candidates
        else:
            next_beam = self._select_beam(candidates, self.beam_width)
            return next_beam

    async def _expand_beam_async(
        self, beam: List[DialogueNode], responses_per_turn: int = 2, enable_thinking: bool = False, **gen_kwargs: Any
    ) -> List[DialogueNode]:
        """Expand current beam and select top candidates for next beam using async concurrent processing.

        Args:
            beam: Current beam of nodes
            responses_per_turn: Responses to generate per node
            enable_thinking: Whether to enable thinking mode in chat template
            **gen_kwargs: Generation parameters

        Returns:
            New beam of top-scoring nodes
        """
        candidates = []

        # sampling mode, generate num_responses responses
        rollout_sampling = self.rollout_sampling
        
        # Create async tasks for all non-terminal nodes
        async_tasks = []
        terminal_nodes = []
        
        for node in beam:
            # Skip terminal nodes
            if node.is_terminal:
                terminal_nodes.append(node)
                continue
            
            # Create async task for expanding this node
            task = self.expand_node_async(
                node,
                num_responses=responses_per_turn,
                sampling=rollout_sampling,
                enable_thinking=enable_thinking,
                **gen_kwargs,
            )
            async_tasks.append((node, task))

        # Execute all expansions concurrently
        if async_tasks:
            # Wait for all async tasks to complete
            results = await asyncio.gather(*[task for _, task in async_tasks], return_exceptions=True)
            
            # Process results
            for (node, _), result in zip(async_tasks, results):
                if isinstance(result, Exception):
                    # Handle exception - keep the parent node if expansion failed
                    print(f"Warning: Failed to expand node {node}: {result}")
                    if self.score_function is not None and node.role == "assistant":
                        node.score = self.score_function(node)
                    candidates.append(node)
                else:
                    # result is a list of children
                    children = result
                    
                    # Add children as candidates
                    for child in children:
                        # Only compute scores when a score_function is provided
                        if self.score_function is not None and children[0].role == "assistant":
                            child.score = self.score_function(child)
                        candidates.append(child)

                    # If no children were generated, keep the parent
                    if not children:
                        if self.score_function is not None and node.role == "assistant":
                            node.score = self.score_function(node)
                        candidates.append(node)

        # Add terminal nodes to candidates
        candidates.extend(terminal_nodes)

        # Select next beam
        if self.score_function is None:
            # Fallback: BFS-like traversal (no ranking). Optionally cap by beam_width to avoid explosion.
            return candidates[: self.beam_width] if self.beam_width else candidates
        else:
            next_beam = self._select_beam(candidates, self.beam_width)
            return next_beam

    def _select_beam(
        self, candidates: List[DialogueNode], beam_width: int
    ) -> List[DialogueNode]:
        """Select top scoring candidates for the beam.

        Args:
            candidates: All candidate nodes
            beam_width: Maximum beam size

        Returns:
            Top scoring nodes up to beam_width
        """
        # Score all candidates
        scored_candidates = []
        for node in candidates:
            if node.score is None:
                node.score = self.score_function(node)  # type: ignore
            scored_candidates.append((node.score, node))

        # Sort by score (descending)
        scored_candidates.sort(key=lambda x: x[0], reverse=True)

        # Return top beam_width candidates
        return [node for _, node in scored_candidates[:beam_width]]

    def get_beam_diversity_score(self, beam: List[DialogueNode]) -> float:
        """Calculate diversity score for current beam.

        Higher diversity means more varied conversation paths.

        Args:
            beam: Current beam of nodes

        Returns:
            Diversity score (0.0 to 1.0)
        """
        if len(beam) <= 1:
            return 0.0

        # Simple diversity measure: average edit distance of last messages
        messages = [node.message for node in beam]
        total_distance = 0
        comparisons = 0

        for i in range(len(messages)):
            for j in range(i + 1, len(messages)):
                # Simple word-based distance
                words1 = set(messages[i].lower().split())
                words2 = set(messages[j].lower().split())

                if len(words1) == 0 and len(words2) == 0:
                    distance = 0
                else:
                    distance = 1.0 - len(words1 & words2) / max(len(words1 | words2), 1)

                total_distance += distance
                comparisons += 1

        return total_distance / max(comparisons, 1)

    def get_beam_statistics(self, beam: List[DialogueNode]) -> Dict[str, Any]:
        """Get statistics about current beam state.

        Args:
            beam: Current beam

        Returns:
            Statistics dictionary
        """
        if not beam:
            return {"beam_size": 0}

        scores = [node.score for node in beam if node.score is not None]
        depths = [node.depth for node in beam]
        terminal_count = sum(1 for node in beam if node.is_terminal)

        stats = {
            "beam_size": len(beam),
            "terminal_nodes": terminal_count,
            "non_terminal_nodes": len(beam) - terminal_count,
            "avg_depth": sum(depths) / len(depths),
            "max_depth": max(depths) if depths else 0,
            "min_depth": min(depths) if depths else 0,
            "diversity_score": self.get_beam_diversity_score(beam),
        }

        if scores:
            stats.update(
                {
                    "avg_score": sum(scores) / len(scores),
                    "max_score": max(scores),
                    "min_score": min(scores),
                    "score_std": self._calculate_std(scores),
                }
            )

        return stats

    def _calculate_std(self, values: List[float]) -> float:
        """Calculate standard deviation of a list of values."""
        if len(values) <= 1:
            return 0.0

        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return variance**0.5

    def get_top_k_paths(
        self, root: DialogueNode, k: int = None
    ) -> List[List[Dict[str, str]]]:
        """Get top k conversation paths from the search tree.

        Args:
            root: Root node of search tree
            k: Number of paths to return (defaults to beam_width)

        Returns:
            List of conversation histories sorted by score
        """
        k = k or self.beam_width

        # Get all leaf nodes
        leaf_nodes = root.get_leaf_nodes()

        # If no scoring function, return up to k paths in creation order
        if self.score_function is None:
            return [leaf.get_conversation_history() for leaf in leaf_nodes[:k]]

        # Score and sort
        scored_leaves = []
        for leaf in leaf_nodes:
            if leaf.score is None:
                leaf.score = self.score_function(leaf)  # type: ignore
            scored_leaves.append((leaf.score, leaf))

        scored_leaves.sort(key=lambda x: x[0], reverse=True)

        # Return top k conversation histories
        top_leaves = [leaf for _, leaf in scored_leaves[:k]]
        return [leaf.get_conversation_history() for leaf in top_leaves]
