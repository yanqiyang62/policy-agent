"""Base rollout class for dialogue tree search."""

import asyncio
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from .dialogue_node import DialogueNode

# Import the new model interface from the models module
try:
    from models.base import ModelInterface
except ImportError:
    # Fallback for backward compatibility during transition
    from typing import Protocol

    class ModelInterface(Protocol):
        """Protocol for models used in rollout."""

        def generate_response(
            self,
            conversation_history: List[Dict[str, str]],
            max_length: int = 512,
            temperature: float = 1.0,
            top_p: float = 1.0,
            **kwargs: Any,
        ) -> Tuple[str, Optional[torch.Tensor]]:
            """Generate a response given conversation history."""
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

    def __init__(
        self, rule_func: Callable[[DialogueNode], bool], reason: str = "rule_hit"
    ):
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
        generation_config: Optional[Dict[str, Any]] = None,
        use_actor_for_assistant: bool = False,
    ):
        """Initialize base rollout.

        Args:
            policy_model: Model being trained (for policy optimization)
            actor_model: Model for generating responses (can be same as policy_model)
            termination_conditions: List of conditions that stop search
            max_width: Maximum branching factor / beam width
            generation_config: Default generation parameters
            use_actor_for_assistant: If True, use actor_model for assistant turns as well
        """
        self.policy_model = policy_model
        self.actor_model = actor_model or policy_model
        self.termination_conditions = termination_conditions or []
        self.max_width = max_width
        self.generation_config = generation_config or {}
        self.use_actor_for_assistant = use_actor_for_assistant

        # Default generation settings
        self.default_gen_config = {
            "max_length": 512,
            "temperature": 1.0,
            "top_p": 1.0,
            **self.generation_config,
        }

    @abstractmethod
    def rollout(
        self, root_node: DialogueNode, num_turns: int = 3, is_gen: bool = True, **kwargs: Any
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
        sampling: bool = False,
        enable_thinking: bool = False,
        **gen_kwargs: Any,
    ) -> List[Tuple[str, Optional[torch.Tensor]]]:
        """Generate multiple responses for a conversation.

        Args:
            conversation_history: Current conversation
            model: Model to use (defaults to actor_model)
            num_responses: Number of responses to generate
            sampling: Whether to generate multiple responses (True) or just one (False)
            enable_thinking: Whether to enable thinking mode in chat template
            **gen_kwargs: Override generation config

        Returns:
            List of (response_text, logprobs) tuples
        """
        config = {**self.default_gen_config, "enable_thinking": enable_thinking, **gen_kwargs}

        responses = []

        generate_iteration = 1 if sampling else num_responses

        for _ in range(generate_iteration):
            if not sampling:
                # non-sampling mode, generate 1 response
                result = model.generate_response(conversation_history, **config)
            else:
                # sampling mode, generate num_responses responses
                result = model.generate_response(conversation_history, num_responses=num_responses, **config)
            
            responses += result

        return responses

    async def generate_responses_async(
        self,
        conversation_history: List[Dict[str, str]],
        model: Optional[ModelInterface] = None,
        num_responses: int = 1,
        sampling: bool = False,
        enable_thinking: bool = False,
        **gen_kwargs: Any,
    ) -> List[Tuple[str, Optional[torch.Tensor]]]:
        """Generate multiple responses for a conversation asynchronously.

        Args:
            conversation_history: Current conversation
            model: Model to use (defaults to actor_model)
            num_responses: Number of responses to generate
            sampling: Whether to generate multiple responses (True) or just one (False)
            enable_thinking: Whether to enable thinking mode in chat template
            **gen_kwargs: Override generation config

        Returns:
            List of (response_text, logprobs) tuples
        """
        config = {**self.default_gen_config, "enable_thinking": enable_thinking, **gen_kwargs}

        responses = []

        generate_iteration = 1 if sampling else num_responses

        # Create async tasks for all generation requests
        async_tasks = []
        
        for _ in range(generate_iteration):
            if not sampling:
                # non-sampling mode, generate 1 response
                task = self._generate_single_response_async(model, conversation_history, **config)
            else:
                # sampling mode, generate num_responses responses
                task = self._generate_multiple_responses_async(model, conversation_history, num_responses=num_responses, **config)
            
            async_tasks.append(task)

        # Execute all generation tasks concurrently
        results = await asyncio.gather(*async_tasks, return_exceptions=True)
        
        # Process results
        for result in results:
            if isinstance(result, Exception):
                print(f"Warning: Failed to generate response: {result}")
                # Add empty response as fallback
                responses.append(("", None))
            else:
                responses.extend(result)

        return responses

    async def _generate_single_response_async(
        self, 
        model: Optional[ModelInterface], 
        conversation_history: List[Dict[str, str]], 
        **config: Any
    ) -> List[Tuple[str, Optional[torch.Tensor]]]:
        """Generate a single response asynchronously."""
        # Run the synchronous method in a thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, 
            lambda: model.generate_response(conversation_history, **config)
        )

    async def _generate_multiple_responses_async(
        self, 
        model: Optional[ModelInterface], 
        conversation_history: List[Dict[str, str]], 
        num_responses: int,
        **config: Any
    ) -> List[Tuple[str, Optional[torch.Tensor]]]:
        """Generate multiple responses asynchronously."""
        # Run the synchronous method in a thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, 
            lambda: model.generate_response(conversation_history, num_responses=num_responses, **config)
        )

    def expand_node(
        self,
        node: DialogueNode,
        num_responses: int = 1,
        model: Optional[ModelInterface] = None,
        sampling: bool = False,
        is_gen: bool = True,
        enable_thinking: bool = False,
        **gen_kwargs: Any,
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

        # Determine next role based on conversation history
        # This is more robust than relying on node.role, especially when
        # continuing from existing dialogue history
        next_role = self._get_next_role(node)

        # Get conversation history with persona-specific system messages.
        # If next_role is assistant (policy speaks), prefer assistant-oriented system key;
        # if next_role is user (customer speaks), prefer user-oriented system key.
        system_key = None
        if next_role == "assistant":
            system_key = "system_messages_assistant"
        else:
            system_key = "system_messages_user"
        history = node.get_conversation_history(system_messages_key=system_key)

        # Select model based on next role if not explicitly provided
        # - When assistant responds, use policy_model
        # - Otherwise (e.g., user turn), use actor_model
        if model is None:
            if self.use_actor_for_assistant:
                model_to_use = self.actor_model
            else:
                if next_role == "assistant":
                    model_to_use = self.policy_model
                else:
                    model_to_use = self.actor_model
        else:
            model_to_use = model

        # Normalize history so the underlying LLM always replies as assistant.
        # If the next desired role is 'user', swap user/assistant roles in the
        # history so that the LLM still generates an 'assistant' reply, which we
        # will then attribute to a 'user' turn in the tree.
        normalized_history = self._normalize_history_for_assistant_generation(
            history, next_role
        )

        # Generate responses
        responses = self.generate_responses(
            normalized_history,
            model=model_to_use,
            num_responses=num_responses,
            sampling=sampling,
            enable_thinking=enable_thinking,
            **gen_kwargs,
        )

        # Create child nodes
        children = []
        for i, (response_text, logprobs) in enumerate(responses):
            child = DialogueNode(
                message=response_text,
                role=next_role,
                logprobs=logprobs,  # Save logprobs from rollout time policy (π_old)
                generation_id=f"{node.generation_id or 'root'}_{i}",
                model_name=getattr(model_to_use, "name", "unknown"),
                is_gen=True,
            )

            # Check termination for new child
            should_terminate, reason = self.check_termination(child)
            if should_terminate:
                child.mark_terminal(reason)

            node.add_child(child)
            children.append(child)

        return children

    async def expand_node_async(
        self,
        node: DialogueNode,
        num_responses: int = 1,
        model: Optional[ModelInterface] = None,
        sampling: bool = False,
        is_gen: bool = True,
        enable_thinking: bool = False,
        **gen_kwargs: Any,
    ) -> List[DialogueNode]:
        """Expand a node by generating child responses asynchronously.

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

        # Determine next role based on conversation history
        # This is more robust than relying on node.role, especially when
        # continuing from existing dialogue history
        next_role = self._get_next_role(node)

        # Get conversation history with persona-specific system messages.
        # If next_role is assistant (policy speaks), prefer assistant-oriented system key;
        # if next_role is user (customer speaks), prefer user-oriented system key.
        system_key = None
        if next_role == "assistant":
            system_key = "system_messages_assistant"
        else:
            system_key = "system_messages_user"
        history = node.get_conversation_history(system_messages_key=system_key)

        # Select model based on next role if not explicitly provided
        # - When assistant responds, use policy_model
        # - Otherwise (e.g., user turn), use actor_model
        if model is None:
            if self.use_actor_for_assistant:
                model_to_use = self.actor_model
            else:
                if next_role == "assistant":
                    model_to_use = self.policy_model
                else:
                    model_to_use = self.actor_model
        else:
            model_to_use = model

        # Normalize history so the underlying LLM always replies as assistant.
        # If the next desired role is 'user', swap user/assistant roles in the
        # history so that the LLM still generates an 'assistant' reply, which we
        # will then attribute to a 'user' turn in the tree.
        normalized_history = self._normalize_history_for_assistant_generation(
            history, next_role
        )

        # Generate responses asynchronously
        responses = await self.generate_responses_async(
            normalized_history,
            model=model_to_use,
            num_responses=num_responses,
            sampling=sampling,
            enable_thinking=enable_thinking,
            **gen_kwargs,
        )

        # Create child nodes
        children = []
        for i, (response_text, logprobs) in enumerate(responses):
            child = DialogueNode(
                message=response_text,
                role=next_role,
                logprobs=logprobs,  # Save logprobs from rollout time policy (π_old)
                generation_id=f"{node.generation_id or 'root'}_{i}",
                model_name=getattr(model_to_use, "name", "unknown"),
                is_gen=True,
            )

            # Check termination for new child
            should_terminate, reason = self.check_termination(child)
            if should_terminate:
                child.mark_terminal(reason)

            node.add_child(child)
            children.append(child)

        return children

    def _get_next_role(self, node: DialogueNode) -> str:
        """Determine the next role based on conversation history.

        This method determines who should speak next by examining the full
        conversation history, rather than just the current node's role.
        This is more robust when continuing from existing dialogue history.

        Args:
            node: Current dialogue node

        Returns:
            Next role ("user" or "assistant")
        """
        # Get the conversation history (excluding system messages)
        history = node.get_conversation_history(system_messages_key=None)
        
        # Filter out system messages to get only user/assistant messages
        conversation_turns = [
            turn for turn in history 
            if turn.get("role") in ["user", "assistant"]
        ]
        
        # If there are no turns yet (empty conversation), default to "user" first
        if not conversation_turns:
            return "user"
        
        # The next role should alternate from the last role
        last_role = conversation_turns[-1].get("role", "user")
        next_role = "assistant" if last_role == "user" else "user"
        
        return next_role

    def _normalize_history_for_assistant_generation(
        self, history: List[Dict[str, str]], next_role: str
    ) -> List[Dict[str, str]]:
        """Normalize conversation so the LLM always generates as assistant.

        Many chat LLMs are configured to generate only assistant messages. When the
        desired next role is 'user', we invert user/assistant roles in the provided
        history so that, from the LLM's perspective, the next message is still from
        the assistant. System messages are preserved.

        Args:
            history: Conversation history including any system messages.
            next_role: The desired role for the new node in the dialogue tree.

        Returns:
            A possibly transformed history suitable for assistant-only generation.
        """
        if next_role != "user":
            # No transformation needed when assistant is the next to speak.
            return history

        transformed: List[Dict[str, str]] = []
        for turn in history:
            role = turn.get("role", "user")
            if role == "assistant":
                new_role = "user"
            elif role == "user":
                new_role = "assistant"
            else:
                # Keep system and any other roles unchanged
                new_role = role
            transformed.append({"role": new_role, "content": turn.get("content", "")})
        return transformed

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
            "branching_factor": sum(len(n.children) for n in all_nodes)
            / max(len(all_nodes), 1),
        }
