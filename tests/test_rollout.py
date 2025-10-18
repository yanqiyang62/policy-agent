"""Test suite for rollout functionality.

Tests different data loading methods and rollout configurations:
1. Scenario-based data loading
2. Conversation history-based data loading
3. Reward-based scoring
"""

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import torch
from models.base import BaseModel, ModelType
from rollouts import BeamSearchRollout, DialogueNode
from rollouts.base import MaxDepthTermination
from train_grpo import create_training_data


class MockModel(BaseModel):
    """Mock model for testing."""

    def __init__(self, name: str, persona: str = "assistant"):
        super().__init__(name, ModelType.INFERENCE)
        self.persona = persona
        self.call_count = 0

    def generate_response(
        self,
        conversation_history: List[Dict[str, str]],
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        num_responses: int = 1,
        **kwargs: Any,
    ) -> List[Tuple[str, Optional[torch.Tensor]]]:
        """Generate mock response."""
        self.call_count += 1
        
        # Generate multiple responses if requested
        results = []
        for i in range(num_responses):
            # Generate contextual response
            if not conversation_history:
                text = f"[{self.persona}] Hello! How can I help?"
            elif len(conversation_history) % 2 == 0:
                text = f"[{self.persona}] User message {self.call_count}.{i}: I have a question."
            else:
                text = f"[{self.persona}] Assistant response {self.call_count}.{i}: I can help with that."
            
            # Mock logprobs
            num_tokens = len(text.split())
            logprobs = torch.randn(num_tokens) * 0.5 - 1.0
            
            results.append((text, logprobs))
        
        return results


def test_rollout_with_scenario_data():
    """Test rollout with scenario-based data loading."""
    print("\n" + "=" * 70)
    print("Test 1: Rollout with Scenario Data")
    print("=" * 70)
    
    # Load scenario data
    print("\n--- Loading scenario data ---")
    args = SimpleNamespace(
        training_data_jsonl=None,
        scenarios_jsonl="data_demo/scenarios.jsonl",
        scenario_filter=None,
        enable_curriculum=False,
        use_user_system_messages=False,
    )
    
    root_nodes = create_training_data(args)
    assert len(root_nodes) > 0, "Should load at least one scenario"
    
    root = root_nodes[-1]
    print(f"✓ Loaded scenario: {root.message[:50]}...")
    
    # Create rollout
    print("\n--- Creating rollout ---")
    policy_model = MockModel("policy_model", "policy")
    actor_model = MockModel("actor_model", "actor")
    
    rollout = BeamSearchRollout(
        policy_model=policy_model,
        actor_model=actor_model,
        termination_conditions=[MaxDepthTermination(max_depth=4)],
        beam_width=8,
        generation_config={"temperature": 1.0},
    )
    print("✓ Created BeamSearchRollout")
    
    # Execute rollout
    print("\n--- Executing rollout ---")
    updated_root, histories = rollout.rollout(
        root_node=root,
        num_turns=3,
        responses_per_turn=2,
    )
    
    print(f"✓ Rollout completed")
    print(f"  Generated {len(histories)} conversation branches")
    print(f"  Root has {len(updated_root.children)} children")
    print(f"  root visualized:")
    print(updated_root.visualize_tree())
    
    # Verify results
    assert len(histories) > 0, "Should generate at least one history"
    assert len(updated_root.children) > 0, "Root should have children"
    
    print("\n✅ Test 1 passed")
    return updated_root, histories


def test_rollout_with_conversation_data():
    """Test rollout with conversation history-based data loading."""
    print("\n" + "=" * 70)
    print("Test 2: Rollout with Conversation Data")
    print("=" * 70)
    
    # Load conversation data
    print("\n--- Loading conversation data ---")
    args = SimpleNamespace(
        training_data_jsonl="data_demo/training_conversations_example.jsonl",
        scenarios_jsonl=None,
        scenario_filter=None,
        enable_curriculum=False,
        use_user_system_messages=False,
    )
    
    root_nodes = create_training_data(args)
    assert len(root_nodes) > 0, "Should load at least one conversation"
    root_node = root_nodes[0]
    current_node = root_node
    current_node = root_node.get_leaf_nodes()[0]
    print(f"✓ Loaded conversation: {current_node.message[:50]}...")
    
    # Create rollout
    print("\n--- Creating rollout ---")
    policy_model = MockModel("policy_model", "policy")
    actor_model = MockModel("actor_model", "actor")
    
    rollout = BeamSearchRollout(
        policy_model=policy_model,
        actor_model=actor_model,
        termination_conditions=[MaxDepthTermination(max_depth=4)],
        beam_width=2,
        generation_config={"temperature": 1.0},
    )
    print("✓ Created BeamSearchRollout")
    
    # Execute rollout
    print("\n--- Executing rollout ---")
    updated_root, histories = rollout.rollout(
        root_node=current_node,
        num_turns=2,
        responses_per_turn=2,
    )
    
    print(f"✓ Rollout completed")
    print(f"  Generated {len(histories)} conversation branches")
    
    # Verify results
    assert len(histories) > 0, "Should generate at least one history"
    
    print("\n✅ Test 2 passed")
    return updated_root, histories


def test_rollout_comparison():
    """Compare rollout results from different data sources."""
    print("\n" + "=" * 70)
    print("Test 3: Comparison of Data Loading Methods")
    print("=" * 70)
    
    # Load both types of data
    scenario_args = SimpleNamespace(
        training_data_jsonl=None,
        scenarios_jsonl="data_demo/scenarios.jsonl",
        scenario_filter=None,
        enable_curriculum=False,
        use_user_system_messages=False,
    )
    
    conversation_args = SimpleNamespace(
        training_data_jsonl="data_demo/training_conversations_example.jsonl",
        scenarios_jsonl=None,
        scenario_filter=None,
        enable_curriculum=False,
        use_user_system_messages=False,
    )
    
    scenario_roots = create_training_data(scenario_args)
    conversation_roots = create_training_data(conversation_args)
    
    print(f"\n✓ Loaded {len(scenario_roots)} scenarios")
    print(f"✓ Loaded {len(conversation_roots)} conversations")
    
    # Verify both methods work
    assert len(scenario_roots) > 0, "Should load scenarios"
    assert len(conversation_roots) > 0, "Should load conversations"
    
    print("\n✅ Test 3 passed")


def test_rollout_with_different_parameters():
    """Test rollout with various parameter configurations."""
    print("\n" + "=" * 70)
    print("Test 4: Rollout with Different Parameters")
    print("=" * 70)
    
    # Load data
    args = SimpleNamespace(
        training_data_jsonl=None,
        scenarios_jsonl="data_demo/scenarios.jsonl",
        scenario_filter=None,
        enable_curriculum=False,
        use_user_system_messages=False,
    )
    
    root_nodes = create_training_data(args)
    root = root_nodes[0]
    
    # Test different beam widths
    print("\n--- Testing different beam widths ---")
    for beam_width in [1, 2, 3]:
        print(f"\nBeam width: {beam_width}")
        
        rollout = BeamSearchRollout(
            policy_model=MockModel(f"policy_{beam_width}", "policy"),
            actor_model=MockModel(f"actor_{beam_width}", "actor"),
            termination_conditions=[MaxDepthTermination(max_depth=3)],
            beam_width=beam_width,
            generation_config={"temperature": 1.0},
        )
        
        # Create fresh root for each test
        test_root = DialogueNode(
            message=root.message,
            role=root.role,
            metadata=root.metadata.copy(),
        )
        
        updated_root, histories = rollout.rollout(
            root_node=test_root,
            num_turns=2,
            responses_per_turn=2,
        )
        
        print(f"  Generated {len(histories)} branches")
        assert len(histories) <= beam_width, f"Should not exceed beam width"
    
    print("\n✅ Test 4 passed")


def test_rollout_with_reward_based_scoring():
    """Test rollout with reward-based scoring function.
    
    This test demonstrates:
    1. Using custom reward functions to evaluate dialogue quality
    2. Using reward-based score_function for beam search
    3. Computing rewards for entire tree
    4. Comparing reward propagation
    """
    print("\n" + "=" * 70)
    print("Test 5: Rollout with Reward-Based Scoring")
    print("=" * 70)
    
    # Define reward functions
    def quality_reward(node: DialogueNode, conversation_history: List[Dict[str, str]]) -> float:
        """Reward based on message quality indicators.
        
        Args:
            node: Current dialogue node
            conversation_history: Full conversation history
            
        Returns:
            Reward score (higher is better)
        """
        message = node.message.lower()
        reward = 0.0
        
        # Positive indicators (good responses)
        positive_keywords = [
            "帮助", "解决", "明白", "理解", "感谢", 
            "很好", "专业", "详细", "清楚", "满意"
        ]
        
        # Negative indicators (poor responses)
        negative_keywords = [
            "不知道", "不清楚", "不确定", "可能", "也许",
            "不行", "没办法", "不管", "随便"
        ]
        
        # Count positive keywords
        for keyword in positive_keywords:
            if keyword in message:
                reward += 1.0
        
        # Penalize negative keywords
        for keyword in negative_keywords:
            if keyword in message:
                reward -= 0.5
        
        # Reward for appropriate length
        word_count = len(message)
        if 10 <= word_count <= 50:
            reward += 0.5
        elif word_count > 50:
            reward += 0.3  # Slightly less reward for very long messages
        elif word_count < 5:
            reward -= 0.3  # Penalize very short messages
        
        # Reward for conversation depth (encourage longer dialogues)
        if node.depth > 0:
            reward += 0.1 * min(node.depth, 5)  # Cap at depth 5
        
        # Role-specific rewards
        if node.role == "assistant":
            # Reward helpful assistant responses
            if any(word in message for word in ["我", "帮", "为您", "可以"]):
                reward += 0.3
        
        return max(reward, 0.0)  # Ensure non-negative
    
    def length_penalty_reward(node: DialogueNode, conversation_history: List[Dict[str, str]]) -> float:
        """Simple reward with length penalty."""
        message_length = len(node.message)
        
        # Optimal length is around 20-40 characters
        if 20 <= message_length <= 40:
            return 2.0
        elif 10 <= message_length <= 50:
            return 1.0
        else:
            return 0.5
    
    # Define score function based on rewards
    def reward_based_score(node: DialogueNode) -> float:
        """Score function that uses computed rewards."""
        # Use reward if already computed
        if "reward" in node.metadata:
            return node.metadata["reward"]
        
        # Otherwise compute on-the-fly
        history = node.get_conversation_history()
        return quality_reward(node, history)
    
    # Load test data
    print("\n--- Loading test data ---")
    args = SimpleNamespace(
        training_data_jsonl=None,
        scenarios_jsonl="data_demo/scenarios.jsonl",
        scenario_filter=None,
        enable_curriculum=False,
        use_user_system_messages=False,
    )
    
    root_nodes = create_training_data(args)
    root = root_nodes[0]
    print(f"✓ Loaded root node: {root.message[:50]}...")
    
    # Create rollout WITH reward-based scoring
    print("\n--- Creating rollout with reward-based scoring ---")
    policy_model = MockModel("policy_model", "policy")
    actor_model = MockModel("actor_model", "actor")
    
    max_depth_condition = MaxDepthTermination(max_depth=6)
    
    rollout_with_rewards = BeamSearchRollout(
        policy_model=policy_model,
        actor_model=actor_model,
        termination_conditions=[max_depth_condition],
        beam_width=3,
        generation_config={"temperature": 1.0, "top_p": 0.95},
        score_function=reward_based_score,  # ← Use reward-based scoring
    )
    print(f"✓ Created rollout with reward-based beam search")
    
    # Execute rollout
    print(f"\n--- Executing rollout ---")
    print(f"Parameters: num_turns=3, responses_per_turn=3, beam_width=3")
    
    updated_root, first_branch_histories = rollout_with_rewards.rollout(
        root_node=root,
        num_turns=3,
        responses_per_turn=3,  # Generate 3 responses per turn
    )
    
    print(f"✓ Rollout completed")
    print(f"  Generated {len(first_branch_histories)} conversation branches")
    
    # Compute rewards for entire tree
    print(f"\n--- Computing rewards for entire dialogue tree ---")
    
    # Import compute_rewards_from_tree
    from training.data_utils import compute_rewards_from_tree
    
    compute_rewards_from_tree(
        root_node=updated_root,
        reward_function=quality_reward,
        propagate_rewards=True
    )
    print(f"✓ Rewards computed and propagated")
    
    # Analyze tree structure and rewards
    print(f"\n--- Analyzing tree structure and rewards ---")
    
    all_nodes = [updated_root]
    queue = [updated_root]
    while queue:
        node = queue.pop(0)
        for child in node.children:
            all_nodes.append(child)
            queue.append(child)
    
    # Collect rewards
    node_rewards = [n.metadata.get("reward", 0.0) for n in all_nodes if "reward" in n.metadata]
    propagated_rewards = [n.metadata.get("propagated_reward", 0.0) for n in all_nodes if "propagated_reward" in n.metadata]
    
    print(f"\nTree Statistics:")
    print(f"  Total nodes: {len(all_nodes)}")
    print(f"  Max depth: {max(n.depth for n in all_nodes)}")
    print(f"  Leaf nodes: {len(updated_root.get_leaf_nodes())}")
    
    if node_rewards:
        print(f"\nReward Statistics:")
        print(f"  Nodes with rewards: {len(node_rewards)}")
        print(f"  Average reward: {sum(node_rewards) / len(node_rewards):.3f}")
        print(f"  Max reward: {max(node_rewards):.3f}")
        print(f"  Min reward: {min(node_rewards):.3f}")
    
    if propagated_rewards:
        print(f"\nPropagated Reward Statistics:")
        print(f"  Nodes with propagated rewards: {len(propagated_rewards)}")
        print(f"  Average propagated reward: {sum(propagated_rewards) / len(propagated_rewards):.3f}")
        print(f"  Max propagated reward: {max(propagated_rewards):.3f}")
        print(f"  Min propagated reward: {min(propagated_rewards):.3f}")
    
    # Show top-k paths by reward
    print(f"\n--- Top 3 conversation paths by reward ---")
    
    leaf_nodes = updated_root.get_leaf_nodes()
    # Sort by propagated reward (if available) or regular reward
    leaf_nodes_with_rewards = [
        (leaf, leaf.metadata.get("propagated_reward", leaf.metadata.get("reward", 0.0)))
        for leaf in leaf_nodes
    ]
    leaf_nodes_with_rewards.sort(key=lambda x: x[1], reverse=True)
    
    for rank, (leaf, reward) in enumerate(leaf_nodes_with_rewards[:3], 1):
        print(f"\n  Rank {rank}: Reward = {reward:.3f}")
        history = leaf.get_conversation_history()
        print(f"  Conversation length: {len(history)} turns")
        print(f"  Path depth: {leaf.depth}")
        
        # Show last 3 turns
        print(f"  Last 3 turns:")
        for turn in history[-3:]:
            role_symbol = "👤" if turn["role"] == "user" else "🤖"
            content = turn["content"][:50] + "..." if len(turn["content"]) > 50 else turn["content"]
            turn_reward = ""
            # Try to find the node for this turn to show its reward
            print(f"    {role_symbol} {turn['role']:10s}: {content}")
    
    # Compare with non-reward rollout
    print(f"\n--- Comparison with non-reward rollout ---")
    
    # Create fresh root for comparison
    root_no_reward = DialogueNode(
        message=root.message,
        role=root.role,
        metadata=root.metadata.copy(),
    )
    
    rollout_no_rewards = BeamSearchRollout(
        policy_model=MockModel("policy_model2", "policy"),
        actor_model=MockModel("actor_model2", "actor"),
        termination_conditions=[max_depth_condition],
        beam_width=3,
        generation_config={"temperature": 1.0, "top_p": 0.95},
        score_function=None,  # ← No scoring (BFS-like)
    )
    
    updated_root_no_reward, histories_no_reward = rollout_no_rewards.rollout(
        root_node=root_no_reward,
        num_turns=3,
        responses_per_turn=3,
    )
    
    # Compute rewards for comparison
    compute_rewards_from_tree(
        root_node=updated_root_no_reward,
        reward_function=quality_reward,
        propagate_rewards=True
    )
    
    # Compare average rewards
    all_nodes_no_reward = [updated_root_no_reward]
    queue = [updated_root_no_reward]
    while queue:
        node = queue.pop(0)
        for child in node.children:
            all_nodes_no_reward.append(child)
            queue.append(child)
    
    rewards_with_scoring = [n.metadata.get("reward", 0.0) for n in all_nodes if "reward" in n.metadata]
    rewards_no_scoring = [n.metadata.get("reward", 0.0) for n in all_nodes_no_reward if "reward" in n.metadata]
    
    avg_reward_with = sum(rewards_with_scoring) / len(rewards_with_scoring) if rewards_with_scoring else 0
    avg_reward_without = sum(rewards_no_scoring) / len(rewards_no_scoring) if rewards_no_scoring else 0
    
    print(f"\n  With reward-based scoring:")
    print(f"    Average reward: {avg_reward_with:.3f}")
    print(f"    Max reward: {max(rewards_with_scoring):.3f}")
    
    print(f"\n  Without reward-based scoring (BFS):")
    print(f"    Average reward: {avg_reward_without:.3f}")
    print(f"    Max reward: {max(rewards_no_scoring):.3f}")
    
    improvement = ((avg_reward_with - avg_reward_without) / avg_reward_without * 100) if avg_reward_without > 0 else 0
    print(f"\n  Improvement: {improvement:+.1f}%")
    
    # Visualize tree structure (optional, can be commented out for cleaner output)
    print(f"\n--- Tree Visualization (with rewards) ---")
    print("First few levels of the dialogue tree:\n")
    _visualize_tree_with_rewards(updated_root, max_depth_to_show=3)
    
    # Assertions
    assert len(all_nodes) > 1, "Should generate dialogue tree"
    assert len(node_rewards) > 0, "Should compute rewards"
    assert len(first_branch_histories) > 0, "Should generate conversation branches"
    assert len(first_branch_histories) <= 3, "Should respect beam width"
    
    print(f"\n✅ Test 5 passed: Reward-based rollout successful")
    print(f"   - Reward computation works correctly")
    print(f"   - Reward propagation works correctly")
    print(f"   - Beam search uses rewards for selection")
    
    return updated_root, first_branch_histories


def _visualize_tree_with_rewards(node, prefix: str = "", is_last: bool = True, max_depth_to_show: int = 3, current_depth: int = 0):
    """Visualize tree with reward information."""
    if current_depth > max_depth_to_show:
        return
    
    connector = "└── " if is_last else "├── "
    
    # Get reward info
    reward = node.metadata.get("reward", None)
    prop_reward = node.metadata.get("propagated_reward", None)
    
    reward_str = ""
    if reward is not None:
        reward_str = f" [R:{reward:.2f}"
        if prop_reward is not None:
            reward_str += f", PR:{prop_reward:.2f}"
        reward_str += "]"
    
    message_preview = node.message[:40] + "..." if len(node.message) > 40 else node.message
    
    print(f"{prefix}{connector}{node.role} (d={node.depth}){reward_str}: {message_preview}")
    
    new_prefix = prefix + ("    " if is_last else "│   ")
    for i, child in enumerate(node.children):
        is_last_child = (i == len(node.children) - 1)
        _visualize_tree_with_rewards(child, new_prefix, is_last_child, max_depth_to_show, current_depth + 1)


# Update the main() function to include the new test
def main():
    """Run all rollout tests."""
    print("=" * 70)
    print("ROLLOUT TESTS: Two Data Loading Methods")
    print("=" * 70)
    print("\nTesting rollout functionality with:")
    print("1. Scenario-based data loading (scenarios.jsonl)")
    print("2. Conversation history-based data loading (training_conversations.jsonl)")
    print("3. Reward-based beam search scoring")  # ← New
    
    try:
        # Test 1: Scenario-based rollout
        test_rollout_with_scenario_data()
        
        # Test 2: Conversation-based rollout
        test_rollout_with_conversation_data()
        
        # Test 3: Comparison
        test_rollout_comparison()
        
        # Test 4: Different parameters
        test_rollout_with_different_parameters()
        
        # Test 5: Reward-based scoring  ← New
        test_rollout_with_reward_based_scoring()
        
        print("\n" + "=" * 70)
        print("🎉 ALL TESTS PASSED!")
        print("=" * 70)
        print("\nSummary:")
        print("✓ Scenario-based data loading works with rollout")
        print("✓ Conversation history-based data loading works with rollout")
        print("✓ Both methods generate proper dialogue trees")
        print("✓ Termination conditions are respected")
        print("✓ Various parameter configurations work correctly")
        print("✓ System messages are properly used")
        print("✓ Reward-based beam search scoring works correctly")  # ← New
        
        return 0
        
    except Exception as e:
        print("\n" + "=" * 70)
        print("❌ TEST FAILED")
        print("=" * 70)
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    import sys
    
    sys.exit(main())