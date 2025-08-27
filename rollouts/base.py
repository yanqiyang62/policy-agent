"""Base rollout class for dialogue tree search."""
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

import torch

from .dialogue_node import DialogueNode


class ModelInterface(Protocol):
    """Protocol for models used in rollout.
    
    Models should implement this interface to be compatible with rollout search.
    """
    
    def generate_response(
        self,
        conversation_history: List[Dict[str, str]],
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        **kwargs: Any
    ) -> Tuple[str, Optional[torch.Tensor]]:
        """Generate a response given conversation history.
        
        Args:
            conversation_history: List of {"role": str, "content": str}
            max_length: Maximum token length for generation
            temperature: Sampling temperature 
            top_p: Top-p sampling parameter
            **kwargs: Additional generation parameters
            
        Returns:
            Tuple of (generated_text, logprobs_tensor_or_none)
        """
        ...


class TerminationCondition(ABC):
    """Abstract base class for termination conditions."""
    
    @abstractmethod
    def should_terminate(self, node: DialogueNode) -> Tuple[bool, str]:
        """Check if search should terminate at this node.
        
        Args:
            node: Current dialogue node
            
        Returns:
            Tuple of (should_terminate, reason)
        """
        pass


class MaxDepthTermination(TerminationCondition):
    """Terminate when maximum depth is reached."""
    
    def __init__(self, max_depth: int):
        self.max_depth = max_depth
    
    def should_terminate(self, node: DialogueNode) -> Tuple[bool, str]:
        if node.depth >= self.max_depth:
            return True, "max_depth"
        return False, ""


class RuleBasedTermination(TerminationCondition):
    """Terminate when a rule is hit (custom function)."""
    
    def __init__(self, rule_func: Callable[[DialogueNode], bool], reason: str = "rule_hit"):
        """Initialize with a custom rule function.
        
        Args:
            rule_func: Function that takes a DialogueNode and returns bool
            reason: Reason string to use when rule is hit
        """
        self.rule_func = rule_func
        self.reason = reason
    
    def should_terminate(self, node: DialogueNode) -> Tuple[bool, str]:
        if self.rule_func(node):
            return True, self.reason
        return False, ""


class BaseRollout(ABC):
    """Abstract base class for rollout implementations.
    
    Rollout performs tree search by expanding dialogue nodes with model generations.
    Supports different search strategies (beam search, tree search, etc.) through
    subclass implementations.
    """
    
    def __init__(
        self,
        policy_model: ModelInterface,
        actor_model: Optional[ModelInterface] = None,
        termination_conditions: Optional[List[TerminationCondition]] = None,
        max_width: int = 4,
        generation_config: Optional[Dict[str, Any]] = None
    ):
        """Initialize base rollout.
        
        Args:
            policy_model: Model being trained (for policy optimization)
            actor_model: Model for generating responses (can be same as policy_model)
            termination_conditions: List of conditions that stop search
            max_width: Maximum branching factor / beam width
            generation_config: Default generation parameters
        """
        self.policy_model = policy_model
        self.actor_model = actor_model or policy_model
        self.termination_conditions = termination_conditions or []
        self.max_width = max_width
        self.generation_config = generation_config or {}
        
        # Default generation settings
        self.default_gen_config = {
            "max_length": 512,
            "temperature": 1.0,
            "top_p": 1.0,
            **self.generation_config
        }
    
    @abstractmethod
    def rollout(
        self,
        root_node: DialogueNode,
        num_turns: int = 3,
        **kwargs: Any
    ) -> Tuple[DialogueNode, List[List[Dict[str, str]]]]:
        """Perform rollout search from root node.
        
        Args:
            root_node: Starting node for search
            num_turns: Number of dialogue turns to generate
            **kwargs: Additional search parameters
            
        Returns:
            Tuple of (updated_root_node, first_branch_conversation_histories)
        """
        pass
    
    def check_termination(self, node: DialogueNode) -> Tuple[bool, str]:
        """Check all termination conditions for a node.
        
        Args:
            node: Node to check
            
        Returns:
            Tuple of (should_terminate, reason)
        """
        for condition in self.termination_conditions:
            should_terminate, reason = condition.should_terminate(node)
            if should_terminate:
                return True, reason
        return False, ""
    
    def generate_responses(
        self,
        conversation_history: List[Dict[str, str]],
        model: Optional[ModelInterface] = None,
        num_responses: int = 1,
        **gen_kwargs: Any
    ) -> List[Tuple[str, Optional[torch.Tensor]]]:
        """Generate multiple responses for a conversation.
        
        Args:
            conversation_history: Current conversation
            model: Model to use (defaults to actor_model)
            num_responses: Number of responses to generate
            **gen_kwargs: Override generation config
            
        Returns:
            List of (response_text, logprobs) tuples
        """
        model = model or self.actor_model
        config = {**self.default_gen_config, **gen_kwargs}
        
        responses = []
        for _ in range(num_responses):
            response, logprobs = model.generate_response(
                conversation_history, **config
            )
            responses.append((response, logprobs))
        
        return responses
    
    def expand_node(
        self,
        node: DialogueNode,
        num_responses: int = 1,
        model: Optional[ModelInterface] = None,
        **gen_kwargs: Any
    ) -> List[DialogueNode]:
        """Expand a node by generating child responses.
        
        Args:
            node: Parent node to expand
            num_responses: Number of child responses to generate
            model: Model to use for generation
            **gen_kwargs: Generation parameters
            
        Returns:
            List of new child nodes
        """
        # Check if node is terminal
        should_terminate, reason = self.check_termination(node)
        if should_terminate:
            node.mark_terminal(reason)
            return []
        
        # Get conversation history
        history = node.get_conversation_history()
        
        # Determine next role (alternate between user/assistant)
        next_role = "assistant" if node.role == "user" else "user"
        
        # Generate responses
        responses = self.generate_responses(
            history, model=model, num_responses=num_responses, **gen_kwargs
        )
        
        # Create child nodes
        children = []
        for i, (response_text, logprobs) in enumerate(responses):
            child = DialogueNode(
                message=response_text,
                role=next_role,
                logprobs=logprobs,
                generation_id=f"{node.generation_id or 'root'}_{i}",
                model_name=getattr(model or self.actor_model, "name", "unknown")
            )
            
            # Check termination for new child
            should_terminate, reason = self.check_termination(child)
            if should_terminate:
                child.mark_terminal(reason)
            
            node.add_child(child)
            children.append(child)
        
        return children
    
    def score_node(self, node: DialogueNode) -> float:
        """Score a node for search prioritization.
        
        Default implementation returns 0.0. Subclasses can override
        for more sophisticated scoring.
        
        Args:
            node: Node to score
            
        Returns:
            Score (higher is better)
        """
        return 0.0
    
    def add_termination_condition(self, condition: TerminationCondition) -> None:
        """Add a termination condition."""
        self.termination_conditions.append(condition)
    
    def get_search_statistics(self, root: DialogueNode) -> Dict[str, Any]:
        """Get statistics about the search tree.
        
        Args:
            root: Root node of search tree
            
        Returns:
            Dictionary with search statistics
        """
        all_nodes = [root]
        queue = [root]
        
        while queue:
            node = queue.pop(0)
            for child in node.children:
                all_nodes.append(child)
                queue.append(child)
        
        terminal_nodes = [n for n in all_nodes if n.is_terminal]
        leaf_nodes = [n for n in all_nodes if not n.children]
        
        depths = [n.depth for n in all_nodes]
        
        return {
            "total_nodes": len(all_nodes),
            "terminal_nodes": len(terminal_nodes),
            "leaf_nodes": len(leaf_nodes),
            "max_depth": max(depths) if depths else 0,
            "avg_depth": sum(depths) / len(depths) if depths else 0,
            "branching_factor": sum(len(n.children) for n in all_nodes) / max(len(all_nodes), 1)
        }
