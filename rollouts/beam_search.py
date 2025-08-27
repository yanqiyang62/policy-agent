"""Beam search implementation for dialogue rollout."""

from __future__ import annotations

import heapq
from typing import Any, Dict, List, Optional, Tuple

from .base import BaseRollout, ModelInterface, TerminationCondition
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
        expand_all_nodes: bool = True,
        score_function: Optional[callable] = None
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
            generation_config=generation_config
        )
        
        self.beam_width = beam_width
        self.expand_all_nodes = expand_all_nodes
        self.score_function = score_function or self._default_score_function
    
    def _default_score_function(self, node: DialogueNode) -> float:
        """Default scoring function for beam search.
        
        Uses a combination of factors:
        - Length normalization (avoid favoring shorter sequences)
        - Terminal bonus/penalty based on reason
        - Custom metadata scores if available
        
        Args:
            node: Node to score
            
        Returns:
            Score (higher is better)
        """
        score = 0.0
        
        # Base score from metadata if available
        if node.score is not None:
            score = node.score
        
        # Length normalization (avoid bias toward shorter sequences)
        length_penalty = 0.1 * node.depth
        score = score - length_penalty
        
        # Terminal node adjustments
        if node.is_terminal:
            if node.terminal_reason == "rule_hit":
                score += 1.0  # Bonus for successful termination
            elif node.terminal_reason == "max_depth":
                score -= 0.5  # Penalty for depth limit
        
        # Custom metadata scoring
        if "quality_score" in node.metadata:
            score += node.metadata["quality_score"]
        
        return score
    
    def rollout(
        self,
        root_node: DialogueNode,
        num_turns: int = 3,
        responses_per_turn: int = 2,
        **kwargs: Any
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
        # Initialize beam with root node
        current_beam = [root_node]
        
        # Perform beam search for specified number of turns
        for turn in range(num_turns):
            current_beam = self._expand_beam(
                current_beam, 
                responses_per_turn=responses_per_turn,
                **kwargs
            )
            
            # Early termination if all nodes are terminal
            if all(node.is_terminal for node in current_beam):
                break
        
        # Get conversation histories from first branching point
        first_branch_histories = root_node.get_first_branch_histories(
            max_width=self.beam_width
        )
        
        return root_node, first_branch_histories
    
    def _expand_beam(
        self,
        beam: List[DialogueNode],
        responses_per_turn: int = 2,
        **gen_kwargs: Any
    ) -> List[DialogueNode]:
        """Expand current beam and select top candidates for next beam.
        
        Args:
            beam: Current beam of nodes
            responses_per_turn: Responses to generate per node
            **gen_kwargs: Generation parameters
            
        Returns:
            New beam of top-scoring nodes
        """
        candidates = []
        
        for node in beam:
            # Skip terminal nodes
            if node.is_terminal:
                candidates.append(node)
                continue
            
            # Expand node
            children = self.expand_node(
                node,
                num_responses=responses_per_turn,
                **gen_kwargs
            )
            
            # Add children as candidates
            for child in children:
                child.score = self.score_function(child)
                candidates.append(child)
            
            # If no children were generated, keep the parent
            if not children:
                node.score = self.score_function(node)
                candidates.append(node)
        
        # Select top candidates for next beam
        next_beam = self._select_beam(candidates, self.beam_width)
        
        return next_beam
    
    def _select_beam(self, candidates: List[DialogueNode], beam_width: int) -> List[DialogueNode]:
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
                node.score = self.score_function(node)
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
            "diversity_score": self.get_beam_diversity_score(beam)
        }
        
        if scores:
            stats.update({
                "avg_score": sum(scores) / len(scores),
                "max_score": max(scores),
                "min_score": min(scores),
                "score_std": self._calculate_std(scores)
            })
        
        return stats
    
    def _calculate_std(self, values: List[float]) -> float:
        """Calculate standard deviation of a list of values."""
        if len(values) <= 1:
            return 0.0
        
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return variance ** 0.5
    
    def get_top_k_paths(self, root: DialogueNode, k: int = None) -> List[List[Dict[str, str]]]:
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
        
        # Score and sort
        scored_leaves = []
        for leaf in leaf_nodes:
            if leaf.score is None:
                leaf.score = self.score_function(leaf)
            scored_leaves.append((leaf.score, leaf))
        
        scored_leaves.sort(key=lambda x: x[0], reverse=True)
        
        # Return top k conversation histories
        top_leaves = [leaf for _, leaf in scored_leaves[:k]]
        return [leaf.get_conversation_history() for leaf in top_leaves]
