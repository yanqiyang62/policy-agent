"""Tree search implementation for dialogue rollout."""

from __future__ import annotations

import random
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from .base import BaseRollout, ModelInterface, TerminationCondition
from .dialogue_node import DialogueNode


class SearchStrategy(Enum):
    """Different tree search strategies."""
    BREADTH_FIRST = "breadth_first"
    DEPTH_FIRST = "depth_first"
    BEST_FIRST = "best_first"
    MONTE_CARLO = "monte_carlo"
    ADAPTIVE = "adaptive"


class TreeSearchRollout(BaseRollout):
    """General tree search rollout implementation.
    
    Supports multiple search strategies and can dynamically adjust
    the search based on intermediate results and termination conditions.
    """
    
    def __init__(
        self,
        policy_model: ModelInterface,
        actor_model: Optional[ModelInterface] = None,
        termination_conditions: Optional[List[TerminationCondition]] = None,
        max_width: int = 4,
        generation_config: Optional[Dict[str, Any]] = None,
        search_strategy: SearchStrategy = SearchStrategy.BEST_FIRST,
        max_nodes: int = 100,
        score_function: Optional[callable] = None,
        exploration_weight: float = 1.0
    ):
        """Initialize tree search rollout.
        
        Args:
            policy_model: Model being trained
            actor_model: Model for generating responses
            termination_conditions: Conditions to stop search
            max_width: Maximum branching factor per node
            generation_config: Generation parameters
            search_strategy: Strategy for node selection and expansion
            max_nodes: Maximum total nodes in search tree
            score_function: Custom function to score nodes
            exploration_weight: Weight for exploration vs exploitation
        """
        super().__init__(
            policy_model=policy_model,
            actor_model=actor_model,
            termination_conditions=termination_conditions,
            max_width=max_width,
            generation_config=generation_config
        )
        
        self.search_strategy = search_strategy
        self.max_nodes = max_nodes
        self.score_function = score_function or self._default_score_function
        self.exploration_weight = exploration_weight
        
        # Search state
        self.total_nodes = 0
        self.search_statistics = {}
    
    def _default_score_function(self, node: DialogueNode) -> float:
        """Default scoring function for tree search.
        
        Incorporates multiple factors for node evaluation.
        
        Args:
            node: Node to score
            
        Returns:
            Score (higher is better)
        """
        score = 0.0
        
        # Base score from metadata
        if node.score is not None:
            score = node.score
        
        # Reward deeper exploration (controlled by strategy)
        if self.search_strategy == SearchStrategy.DEPTH_FIRST:
            score += 0.1 * node.depth
        elif self.search_strategy == SearchStrategy.BREADTH_FIRST:
            score -= 0.1 * node.depth
        
        # Terminal node bonuses
        if node.is_terminal:
            if node.terminal_reason == "rule_hit":
                score += 2.0  # High reward for successful completion
            elif node.terminal_reason == "max_depth":
                score -= 1.0  # Penalty for depth limit
        
        # Diversity bonus (prefer nodes with fewer siblings)
        if node.parent:
            sibling_count = len(node.parent.children)
            diversity_bonus = 1.0 / max(sibling_count, 1)
            score += 0.5 * diversity_bonus
        
        # Quality indicators from metadata
        if "quality_score" in node.metadata:
            score += node.metadata["quality_score"]
        
        if "coherence_score" in node.metadata:
            score += 0.5 * node.metadata["coherence_score"]
            
        return score
    
    def rollout(
        self,
        root_node: DialogueNode,
        num_turns: int = 3,
        responses_per_expansion: int = 2,
        **kwargs: Any
    ) -> Tuple[DialogueNode, List[List[Dict[str, str]]]]:
        """Perform tree search rollout.
        
        Args:
            root_node: Starting dialogue node
            num_turns: Number of dialogue turns to simulate
            responses_per_expansion: Number of responses per node expansion
            **kwargs: Additional parameters
            
        Returns:
            Tuple of (root_node, first_branch_histories)
        """
        self.total_nodes = 1  # Count root
        self.search_statistics = {"expansions": 0, "terminal_hits": 0}
        
        # Initialize frontier with root node
        frontier = [root_node]
        
        # Search until termination conditions
        while frontier and self.total_nodes < self.max_nodes:
            # Select next node to expand based on strategy
            node_to_expand = self._select_node(frontier)
            
            if node_to_expand is None:
                break
            
            # Expand the selected node
            new_children = self._expand_node_strategic(
                node_to_expand,
                responses_per_expansion,
                **kwargs
            )
            
            if new_children:
                self.search_statistics["expansions"] += 1
                self.total_nodes += len(new_children)
                
                # Update frontier
                frontier = self._update_frontier(frontier, node_to_expand, new_children)
            else:
                # No children generated, remove from frontier
                if node_to_expand in frontier:
                    frontier.remove(node_to_expand)
            
            # Check if we've reached sufficient depth
            max_depth = max(node.depth for node in self._get_all_nodes(root_node))
            if max_depth >= num_turns:
                break
        
        # Get conversation histories from first branching point
        first_branch_histories = root_node.get_first_branch_histories(
            max_width=self.max_width
        )
        
        return root_node, first_branch_histories
    
    def _select_node(self, frontier: List[DialogueNode]) -> Optional[DialogueNode]:
        """Select next node for expansion based on search strategy.
        
        Args:
            frontier: List of candidate nodes
            
        Returns:
            Selected node or None if no valid candidates
        """
        # Filter out terminal nodes
        expandable = [node for node in frontier if not node.is_terminal]
        
        if not expandable:
            return None
        
        if self.search_strategy == SearchStrategy.BREADTH_FIRST:
            return self._select_breadth_first(expandable)
        elif self.search_strategy == SearchStrategy.DEPTH_FIRST:
            return self._select_depth_first(expandable)
        elif self.search_strategy == SearchStrategy.BEST_FIRST:
            return self._select_best_first(expandable)
        elif self.search_strategy == SearchStrategy.MONTE_CARLO:
            return self._select_monte_carlo(expandable)
        elif self.search_strategy == SearchStrategy.ADAPTIVE:
            return self._select_adaptive(expandable)
        else:
            return expandable[0]  # Default fallback
    
    def _select_breadth_first(self, nodes: List[DialogueNode]) -> DialogueNode:
        """Select node with minimum depth."""
        return min(nodes, key=lambda n: n.depth)
    
    def _select_depth_first(self, nodes: List[DialogueNode]) -> DialogueNode:
        """Select node with maximum depth."""
        return max(nodes, key=lambda n: n.depth)
    
    def _select_best_first(self, nodes: List[DialogueNode]) -> DialogueNode:
        """Select highest scoring node."""
        # Score all nodes
        for node in nodes:
            if node.score is None:
                node.score = self.score_function(node)
        
        return max(nodes, key=lambda n: n.score or 0)
    
    def _select_monte_carlo(self, nodes: List[DialogueNode]) -> DialogueNode:
        """Select node using Monte Carlo approach with exploration."""
        # Score all nodes
        for node in nodes:
            if node.score is None:
                node.score = self.score_function(node)
        
        # Add exploration bonus
        scores_with_exploration = []
        for node in nodes:
            exploration_bonus = self.exploration_weight * random.random()
            total_score = (node.score or 0) + exploration_bonus
            scores_with_exploration.append((total_score, node))
        
        return max(scores_with_exploration, key=lambda x: x[0])[1]
    
    def _select_adaptive(self, nodes: List[DialogueNode]) -> DialogueNode:
        """Adaptive selection based on search progress."""
        # Early search: prefer breadth
        if self.total_nodes < self.max_nodes * 0.3:
            return self._select_breadth_first(nodes)
        # Mid search: prefer best scores
        elif self.total_nodes < self.max_nodes * 0.7:
            return self._select_best_first(nodes)
        # Late search: prefer depth completion
        else:
            return self._select_depth_first(nodes)
    
    def _expand_node_strategic(
        self,
        node: DialogueNode,
        num_responses: int,
        **kwargs: Any
    ) -> List[DialogueNode]:
        """Expand node with strategic considerations.
        
        Args:
            node: Node to expand
            num_responses: Number of responses to generate
            **kwargs: Generation parameters
            
        Returns:
            List of new child nodes
        """
        # Adaptive number of responses based on node depth and score
        adjusted_responses = num_responses
        
        # Generate fewer responses for deeper nodes to save computation
        if node.depth >= 2:
            adjusted_responses = max(1, num_responses // 2)
        
        # Generate more responses for high-scoring nodes
        if node.score and node.score > 1.0:
            adjusted_responses = min(self.max_width, adjusted_responses + 1)
        
        # Expand the node
        children = self.expand_node(node, adjusted_responses, **kwargs)
        
        # Score all new children
        for child in children:
            child.score = self.score_function(child)
            
            if child.is_terminal:
                self.search_statistics["terminal_hits"] += 1
        
        return children
    
    def _update_frontier(
        self,
        frontier: List[DialogueNode],
        expanded_node: DialogueNode,
        new_children: List[DialogueNode]
    ) -> List[DialogueNode]:
        """Update frontier after node expansion.
        
        Args:
            frontier: Current frontier
            expanded_node: Node that was just expanded
            new_children: New child nodes
            
        Returns:
            Updated frontier
        """
        # Remove expanded node from frontier
        if expanded_node in frontier:
            frontier.remove(expanded_node)
        
        # Add non-terminal children to frontier
        for child in new_children:
            if not child.is_terminal:
                frontier.append(child)
        
        # Limit frontier size to prevent memory issues
        max_frontier_size = min(50, self.max_nodes // 4)
        if len(frontier) > max_frontier_size:
            # Keep top scoring nodes
            frontier.sort(key=lambda n: n.score or 0, reverse=True)
            frontier = frontier[:max_frontier_size]
        
        return frontier
    
    def _get_all_nodes(self, root: DialogueNode) -> List[DialogueNode]:
        """Get all nodes in the tree rooted at given node."""
        nodes = [root]
        queue = [root]
        
        while queue:
            node = queue.pop(0)
            for child in node.children:
                nodes.append(child)
                queue.append(child)
        
        return nodes
    
    def get_search_paths(self, root: DialogueNode, min_score: float = None) -> List[List[Dict[str, str]]]:
        """Get all complete search paths above a minimum score threshold.
        
        Args:
            root: Root node of search tree
            min_score: Minimum score threshold for paths
            
        Returns:
            List of conversation paths that meet criteria
        """
        leaf_nodes = root.get_leaf_nodes()
        
        valid_paths = []
        for leaf in leaf_nodes:
            if leaf.score is None:
                leaf.score = self.score_function(leaf)
            
            if min_score is None or leaf.score >= min_score:
                path = leaf.get_conversation_history()
                valid_paths.append(path)
        
        # Sort by score (highest first)
        if valid_paths:
            leaf_nodes_with_paths = [
                (leaf, path) for leaf, path in zip(leaf_nodes, valid_paths)
                if min_score is None or leaf.score >= min_score
            ]
            leaf_nodes_with_paths.sort(key=lambda x: x[0].score or 0, reverse=True)
            valid_paths = [path for _, path in leaf_nodes_with_paths]
        
        return valid_paths
    
    def get_tree_statistics(self, root: DialogueNode) -> Dict[str, Any]:
        """Get comprehensive statistics about the search tree.
        
        Args:
            root: Root node
            
        Returns:
            Dictionary with detailed statistics
        """
        stats = super().get_search_statistics(root)
        
        # Add tree-specific statistics
        all_nodes = self._get_all_nodes(root)
        
        # Score statistics
        scores = [node.score for node in all_nodes if node.score is not None]
        if scores:
            stats.update({
                "avg_score": sum(scores) / len(scores),
                "max_score": max(scores),
                "min_score": min(scores),
                "score_range": max(scores) - min(scores)
            })
        
        # Search strategy statistics
        stats.update({
            "search_strategy": self.search_strategy.value,
            "total_expansions": self.search_statistics.get("expansions", 0),
            "terminal_hits": self.search_statistics.get("terminal_hits", 0),
            "completion_rate": (
                self.search_statistics.get("terminal_hits", 0) / max(len(all_nodes), 1)
            )
        })
        
        return stats
