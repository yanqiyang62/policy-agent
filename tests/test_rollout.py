"""Tests for rollout system."""

import sys
from pathlib import Path

# Add project root to path for imports
if __name__ == "__main__":
    project_root = Path(__file__).parent.parent
    sys.path.insert(0, str(project_root))

from typing import Any, Dict, List, Optional, Tuple
import torch

from rollouts import (
    DialogueNode,
    BaseRollout,
    BeamSearchRollout,
    TreeSearchRollout,
)
from rollouts.base import (
    MaxDepthTermination,
    RuleBasedTermination,
    ModelInterface,
)
from rollouts.tree_search import SearchStrategy


class MockModel:
    """Mock model for testing rollout functionality."""
    
    def __init__(self, name: str = "mock_model", responses: Optional[List[str]] = None):
        self.name = name
        self.responses = responses or [
            "This is response 1.",
            "This is response 2.",
            "This is response 3.",
            "This is response 4.",
            "Final response.",
        ]
        self.call_count = 0
    
    def generate_response(
        self,
        conversation_history: List[Dict[str, str]],
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        **kwargs: Any
    ) -> Tuple[str, Optional[torch.Tensor]]:
        """Generate a mock response."""
        # Cycle through responses
        response = self.responses[self.call_count % len(self.responses)]
        self.call_count += 1
        
        # Create mock logprobs
        logprobs = torch.tensor([-1.0, -0.8, -1.2, -0.9])  # Mock token logprobs
        
        return response, logprobs


def test_dialogue_node_basic():
    """Test basic DialogueNode functionality."""
    # Create root node
    root = DialogueNode(message="Hello", role="user")
    assert root.message == "Hello"
    assert root.role == "user"
    assert root.depth == 0
    assert len(root.children) == 0
    assert root.parent is None
    
    # Add child
    child = DialogueNode(message="Hi there!", role="assistant")
    root.add_child(child)
    
    assert len(root.children) == 1
    assert child.parent == root
    assert child.depth == 1


def test_dialogue_node_conversation_history():
    """Test conversation history generation."""
    # Build a simple conversation tree
    root = DialogueNode(message="Hello", role="user")
    child1 = DialogueNode(message="Hi!", role="assistant")
    child2 = DialogueNode(message="How are you?", role="user")
    
    root.add_child(child1)
    child1.add_child(child2)
    
    # Test conversation history
    history = child2.get_conversation_history()
    
    expected = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi!"},
        {"role": "user", "content": "How are you?"}
    ]
    
    assert history == expected


def test_dialogue_node_first_branch_histories():
    """Test first branch histories extraction."""
    # Create tree with branching
    root = DialogueNode(message="Hello", role="user")
    
    # First level - single response
    child1 = DialogueNode(message="Hi!", role="assistant")
    root.add_child(child1)
    
    # Second level - multiple responses (first branch)
    child2a = DialogueNode(message="How are you?", role="user")
    child2b = DialogueNode(message="What's up?", role="user") 
    child1.add_child(child2a)
    child1.add_child(child2b)
    
    # Third level - continue branches
    child3a = DialogueNode(message="I'm good!", role="assistant")
    child3b = DialogueNode(message="Not much!", role="assistant")
    child2a.add_child(child3a)
    child2b.add_child(child3b)
    
    # Get first branch histories
    histories = root.get_first_branch_histories(max_width=2)
    
    assert len(histories) == 2
    
    # Check that we get both conversation branches
    expected_endings = ["I'm good!", "Not much!"]
    actual_endings = [h[-1]["content"] for h in histories]
    
    for ending in expected_endings:
        assert ending in actual_endings


def test_termination_conditions():
    """Test termination conditions."""
    # Max depth termination
    max_depth = MaxDepthTermination(max_depth=2)
    
    node_shallow = DialogueNode(message="test", role="user", depth=1)
    node_deep = DialogueNode(message="test", role="user", depth=3)
    
    should_term, reason = max_depth.should_terminate(node_shallow)
    assert not should_term
    
    should_term, reason = max_depth.should_terminate(node_deep)
    assert should_term
    assert reason == "max_depth"
    
    # Rule-based termination
    def stop_on_goodbye(node: DialogueNode) -> bool:
        return "goodbye" in node.message.lower()
    
    rule_term = RuleBasedTermination(stop_on_goodbye, reason="goodbye_detected")
    
    node_normal = DialogueNode(message="Hello there", role="user")
    node_goodbye = DialogueNode(message="Goodbye everyone", role="user")
    
    should_term, reason = rule_term.should_terminate(node_normal)
    assert not should_term
    
    should_term, reason = rule_term.should_terminate(node_goodbye)
    assert should_term
    assert reason == "goodbye_detected"


def test_beam_search_rollout():
    """Test BeamSearchRollout functionality."""
    # Create mock models
    policy_model = MockModel(name="policy")
    actor_model = MockModel(name="actor")
    
    # Create termination conditions
    max_depth = MaxDepthTermination(max_depth=3)
    
    # Create beam search rollout
    rollout = BeamSearchRollout(
        policy_model=policy_model,
        actor_model=actor_model,
        termination_conditions=[max_depth],
        beam_width=2
    )
    
    # Create root node
    root = DialogueNode(message="Hello", role="user")
    
    # Perform rollout
    updated_root, histories = rollout.rollout(
        root_node=root,
        num_turns=2,
        responses_per_turn=2
    )
    
    # Check results
    assert updated_root == root
    assert len(histories) > 0
    assert all(isinstance(h, list) for h in histories)
    
    # Check that tree was expanded
    assert len(root.children) > 0
    
    # Test beam statistics
    leaf_nodes = root.get_leaf_nodes()
    stats = rollout.get_beam_statistics(leaf_nodes[:rollout.beam_width])
    
    assert "beam_size" in stats
    assert "diversity_score" in stats


def test_tree_search_rollout():
    """Test TreeSearchRollout functionality."""
    # Create mock model
    model = MockModel(name="tree_search")
    
    # Create termination conditions
    max_depth = MaxDepthTermination(max_depth=4)
    
    # Test different search strategies
    strategies = [
        SearchStrategy.BREADTH_FIRST,
        SearchStrategy.DEPTH_FIRST,
        SearchStrategy.BEST_FIRST,
    ]
    
    for strategy in strategies:
        rollout = TreeSearchRollout(
            policy_model=model,
            termination_conditions=[max_depth],
            search_strategy=strategy,
            max_width=2,
            max_nodes=20
        )
        
        # Create root node
        root = DialogueNode(message=f"Test {strategy.value}", role="user")
        
        # Perform rollout
        updated_root, histories = rollout.rollout(
            root_node=root,
            num_turns=3,
            responses_per_expansion=2
        )
        
        # Check results
        assert updated_root == root
        assert len(histories) > 0
        
        # Get tree statistics
        stats = rollout.get_tree_statistics(root)
        assert "search_strategy" in stats
        assert stats["search_strategy"] == strategy.value
        assert "total_nodes" in stats


def test_custom_scoring():
    """Test custom scoring functions."""
    def custom_score(node: DialogueNode) -> float:
        # Score based on message length
        return len(node.message) / 10.0
    
    model = MockModel(responses=[
        "Short",
        "Medium length response", 
        "This is a very long response with many words"
    ])
    
    rollout = BeamSearchRollout(
        policy_model=model,
        beam_width=3,
        score_function=custom_score
    )
    
    root = DialogueNode(message="Test", role="user")
    
    # Expand once to get children with different scores
    children = rollout.expand_node(root, num_responses=3)
    
    # Manually score children since expand_node doesn't auto-score in base class
    for child in children:
        child.score = rollout.score_function(child)
    
    # Check that scores were assigned
    for child in children:
        assert child.score is not None
        assert child.score > 0
    
    # Verify scores correlate with message length
    scores_and_lengths = [(child.score, len(child.message)) for child in children]
    scores_and_lengths.sort(key=lambda x: x[1])  # Sort by length
    
    # Scores should increase with length (roughly)
    prev_score = -1
    for score, length in scores_and_lengths:
        assert score >= prev_score or abs(score - prev_score) < 0.1
        prev_score = score


def test_rollout_with_terminal_conditions():
    """Test rollout behavior with terminal conditions."""
    # Create model that includes "STOP" in some responses
    model = MockModel(responses=[
        "Continue conversation",
        "Keep going",
        "STOP here please",
        "This should not appear"
    ])
    
    def stop_on_stop_word(node: DialogueNode) -> bool:
        return "STOP" in node.message
    
    stop_condition = RuleBasedTermination(stop_on_stop_word, "stop_word")
    max_depth = MaxDepthTermination(max_depth=5)
    
    rollout = TreeSearchRollout(
        policy_model=model,
        termination_conditions=[stop_condition, max_depth],
        max_nodes=10
    )
    
    root = DialogueNode(message="Start", role="user")
    updated_root, histories = rollout.rollout(root, num_turns=4)
    
    # Check that some nodes were marked as terminal
    all_nodes = rollout._get_all_nodes(root)
    terminal_nodes = [node for node in all_nodes if node.is_terminal]
    
    assert len(terminal_nodes) > 0
    
    # Check terminal reasons
    terminal_reasons = [node.terminal_reason for node in terminal_nodes]
    assert any(reason in ["stop_word", "max_depth"] for reason in terminal_reasons)


if __name__ == "__main__":
    # Run individual tests
    test_dialogue_node_basic()
    test_dialogue_node_conversation_history()
    test_dialogue_node_first_branch_histories()
    test_termination_conditions()
    test_beam_search_rollout()
    test_tree_search_rollout()
    test_custom_scoring()
    test_rollout_with_terminal_conditions()
    
    print("All tests passed!")
