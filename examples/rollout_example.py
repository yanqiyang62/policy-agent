"""Example usage of the rollout system with new model architecture."""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from typing import Any, Dict, List, Optional, Tuple
import torch

from rollouts import (
    DialogueNode,
    BeamSearchRollout,
    TreeSearchRollout,
)
from rollouts.base import (
    MaxDepthTermination,
    RuleBasedTermination,
)
from rollouts.tree_search import SearchStrategy
from models import OnlineModel, InferenceModel, OpenAIModel
from models.base import BaseModel, ModelType


class MockModel(BaseModel):
    """Mock model implementation for demonstration."""
    
    def __init__(self, name: str, persona: str = "helpful assistant"):
        super().__init__(name, ModelType.INFERENCE)
        self.persona = persona
        self.generation_count = 0
        
        # Example responses for different contexts
        self.response_templates = {
            "greeting": [
                "Hello! How can I help you today?",
                "Hi there! What can I do for you?",
                "Greetings! I'm here to assist you.",
            ],
            "question": [
                "That's an interesting question. Let me think about it.",
                "I'd be happy to help with that. Here's what I know:",
                "Great question! From my understanding:",
            ],
            "followup": [
                "Is there anything else you'd like to know?",
                "Would you like me to elaborate on any part?",
                "Do you have any follow-up questions?",
            ],
            "default": [
                "I understand. Let me provide some thoughts on this.",
                "That's a good point. Here's my perspective:",
                "Thank you for sharing that. I think:",
            ]
        }
    
    def generate_response(
        self,
        conversation_history: List[Dict[str, str]],
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        **kwargs: Any
    ) -> Tuple[str, Optional[torch.Tensor]]:
        """Generate a contextual response based on conversation history."""
        self.generation_count += 1
        
        # Analyze context to choose appropriate response type
        if not conversation_history:
            response_type = "greeting"
        elif len(conversation_history) == 1:
            response_type = "greeting" 
        elif "question" in conversation_history[-1]["content"].lower() or "?" in conversation_history[-1]["content"]:
            response_type = "question"
        elif len(conversation_history) > 4:
            response_type = "followup"
        else:
            response_type = "default"
        
        # Select response template
        templates = self.response_templates.get(response_type, self.response_templates["default"])
        response = templates[self.generation_count % len(templates)]
        
        # Add some variation based on temperature
        if temperature > 1.0:
            response += f" (variant {self.generation_count})"
        
        # Create mock logprobs (normally from actual model)
        num_tokens = len(response.split())
        logprobs = torch.randn(num_tokens) * 0.5 - 1.0  # Mock token log-probabilities
        
        return response, logprobs


def demonstrate_beam_search():
    """Demonstrate beam search rollout."""
    print("=== Beam Search Rollout Demo ===")
    
    # Create models
    policy_model = ExampleModel("policy_model", "policy assistant")
    actor_model = ExampleModel("actor_model", "actor assistant")
    
    # Set up termination conditions
    max_depth_condition = MaxDepthTermination(max_depth=4)
    
    def conversation_complete(node: DialogueNode) -> bool:
        """Stop when conversation seems complete."""
        message = node.message.lower()
        return any(phrase in message for phrase in [
            "goodbye", "bye", "see you", "thank you for your help"
        ])
    
    completion_condition = RuleBasedTermination(
        conversation_complete, 
        reason="natural_completion"
    )
    
    # Create beam search rollout
    beam_rollout = BeamSearchRollout(
        policy_model=policy_model,
        actor_model=actor_model,
        termination_conditions=[max_depth_condition, completion_condition],
        beam_width=3,
        generation_config={"temperature": 1.2}
    )
    
    # Create initial dialogue node
    root = DialogueNode(
        message="I need help with understanding machine learning concepts.",
        role="user"
    )
    
    print(f"Starting conversation: {root.message}")
    print(f"Beam width: {beam_rollout.beam_width}")
    print()
    
    # Perform rollout
    updated_root, first_branch_histories = beam_rollout.rollout(
        root_node=root,
        num_turns=3,
        responses_per_turn=2
    )
    
    # Display results
    print(f"Generated {len(first_branch_histories)} conversation branches:")
    print()
    
    for i, history in enumerate(first_branch_histories):
        print(f"--- Branch {i+1} ---")
        for turn in history:
            role_display = "🧑" if turn["role"] == "user" else "🤖"
            print(f"{role_display} {turn['role'].title()}: {turn['content']}")
        print()
    
    # Show tree statistics
    stats = beam_rollout.get_search_statistics(updated_root)
    print("Search Statistics:")
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.2f}")
        else:
            print(f"  {key}: {value}")
    print()


def demonstrate_tree_search():
    """Demonstrate tree search with different strategies."""
    print("=== Tree Search Rollout Demo ===")
    
    model = ExampleModel("tree_search_model")
    
    # Create termination conditions
    max_depth = MaxDepthTermination(max_depth=3)
    
    def quality_threshold(node: DialogueNode) -> bool:
        """Stop if we reach a high-quality response."""
        if "interesting question" in node.message.lower():
            node.metadata["quality_score"] = 2.0
            return True
        return False
    
    quality_condition = RuleBasedTermination(quality_threshold, "high_quality")
    
    # Test different search strategies
    strategies = [
        SearchStrategy.BREADTH_FIRST,
        SearchStrategy.DEPTH_FIRST,
        SearchStrategy.BEST_FIRST,
    ]
    
    root_message = "What are the key principles of reinforcement learning?"
    
    for strategy in strategies:
        print(f"--- {strategy.value.upper()} SEARCH ---")
        
        # Create tree search rollout
        tree_rollout = TreeSearchRollout(
            policy_model=model,
            termination_conditions=[max_depth, quality_condition],
            search_strategy=strategy,
            max_width=2,
            max_nodes=15
        )
        
        # Create root node
        root = DialogueNode(message=root_message, role="user")
        
        # Perform rollout
        updated_root, histories = tree_rollout.rollout(
            root_node=root,
            num_turns=2,
            responses_per_expansion=2
        )
        
        # Show results
        print(f"Generated {len(histories)} conversation paths")
        
        # Get tree statistics
        stats = tree_rollout.get_tree_statistics(updated_root)
        print(f"Total nodes: {stats['total_nodes']}")
        print(f"Terminal nodes: {stats['terminal_nodes']}")
        print(f"Max depth: {stats['max_depth']}")
        print(f"Completion rate: {stats['completion_rate']:.2%}")
        
        # Show best path
        if histories:
            best_history = histories[0]
            print("Best conversation path:")
            for turn in best_history:
                role_display = "🧑" if turn["role"] == "user" else "🤖"
                print(f"  {role_display} {turn['content'][:60]}...")
        
        print()


def demonstrate_custom_scoring():
    """Demonstrate custom scoring functions."""
    print("=== Custom Scoring Demo ===")
    
    def relevance_score(node: DialogueNode) -> float:
        """Score based on relevance keywords."""
        message = node.message.lower()
        
        # Positive keywords
        positive_keywords = [
            "learning", "algorithm", "training", "model", 
            "data", "optimization", "neural", "deep"
        ]
        
        # Negative keywords
        negative_keywords = [
            "confused", "unclear", "don't know", "maybe"
        ]
        
        score = 0.0
        
        # Count positive keywords
        for keyword in positive_keywords:
            if keyword in message:
                score += 1.0
        
        # Penalize negative keywords
        for keyword in negative_keywords:
            if keyword in message:
                score -= 0.5
        
        # Bonus for longer, more detailed responses
        word_count = len(message.split())
        if word_count > 20:
            score += 0.5
        
        return max(score, 0.0)  # Ensure non-negative
    
    model = ExampleModel("scoring_model")
    
    # Create rollout with custom scoring
    rollout = BeamSearchRollout(
        policy_model=model,
        beam_width=3,
        score_function=relevance_score,
        termination_conditions=[MaxDepthTermination(3)]
    )
    
    root = DialogueNode(
        message="Explain how neural networks learn from data.",
        role="user"
    )
    
    # Perform rollout
    updated_root, histories = rollout.rollout(root, num_turns=2)
    
    print("Custom scoring results:")
    print(f"Generated {len(histories)} scored conversation paths")
    
    # Show leaf nodes with scores
    leaf_nodes = updated_root.get_leaf_nodes()
    leaf_nodes.sort(key=lambda n: n.score or 0, reverse=True)
    
    print("\nTop scored responses:")
    for i, leaf in enumerate(leaf_nodes[:3]):
        print(f"{i+1}. Score: {leaf.score:.2f}")
        print(f"   Message: {leaf.message[:80]}...")
        print()


def main():
    """Run all demonstrations."""
    print("Rollout System Demonstration")
    print("=" * 50)
    print()
    
    try:
        demonstrate_beam_search()
        print("\n" + "="*50 + "\n")
        
        demonstrate_tree_search()
        print("\n" + "="*50 + "\n")
        
        demonstrate_custom_scoring()
        
        print("All demonstrations completed successfully!")
        
    except Exception as e:
        print(f"Error during demonstration: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
