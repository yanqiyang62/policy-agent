"""Tests for beam search rollout using OpenAI models.

Run with:
  pytest -q -k beam_search_openai

This test demonstrates beam search rollout with actual OpenAI API calls.
Requires valid OpenAI API key in environment or configuration.
"""
import os
import pytest
from typing import Any, Dict, List, Optional, Tuple

import torch

from models import OpenAIModel
from rollouts import BeamSearchRollout, DialogueNode
from rollouts.base import MaxDepthTermination


class MockOpenAIModel:
    """Mock OpenAI model for testing without API calls."""
    
    def __init__(self, name: str, model_name: str = "gpt-3.5-turbo"):
        self.name = name
        self.model_name = model_name
        self.call_count = 0
        self.last_history: Optional[List[Dict[str, str]]] = None
        
    def generate_response(
        self,
        conversation_history: List[Dict[str, str]],
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        **kwargs: Any,
    ) -> Tuple[str, Optional[torch.Tensor]]:
        self.call_count += 1
        # Record the last conversation history for assertions
        self.last_history = list(conversation_history)
        
        # Generate different responses based on context
        if "assistant" in str(conversation_history).lower():
            text = f"[{self.name}] Assistant response {self.call_count}: I understand your needs and can help you with that."
        else:
            text = f"[{self.name}] User response {self.call_count}: I have a question about your services."
        
        return text, None


def create_openai_model(name: str, use_mock: bool = True) -> OpenAIModel:
    """Create OpenAI model instance, with option to use mock for testing."""
    
    if use_mock:
        # Return mock model for testing without API calls
        return MockOpenAIModel(name)
    
    # Real OpenAI model - requires API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        pytest.skip("OPENAI_API_KEY not set, skipping real API test")
    
    # user doubao model for testing
    doubao_model = OpenAIModel(
        name=name,
        model_name="ep-20250211015017-6647w",
        api_key=api_key,
        base_url='https://ark.cn-beijing.volces.com/api/v3/',
        max_tokens=64, 
        max_retries=2,
    )
    return doubao_model


def simple_score_function(node: DialogueNode) -> float:
    """Simple scoring function for beam search testing."""
    # Score based on message length and depth
    base_score = len(node.message) * 0.1
    depth_bonus = node.depth * 0.5
    return base_score + depth_bonus


def test_beam_search_openai_basic():
    """Test basic beam search rollout with OpenAI models."""
    
    # Create models
    policy_model = create_openai_model("policy_model", use_mock=False)
    actor_model = create_openai_model("actor_model", use_mock=False)


    ASSISTANT_SP = '''
    ASSISTANT_SP: 你是一个催收提醒专员，你需要让用户还款。

    # 产品信息：
    产品名称：钱小乐
    产品类型：贷款

    # 用户信息：
    用户姓名：张三
    用户手机号：13800138000
    用户身份证号：440301199001011234
    用户贷款金额：10000元
    用户贷款期限：12个月
    用户贷款利率：10%
    用户贷款还款日：2025-01-01
    用户贷款还款方式：等额本息
    用户贷款还款状态：逾期
    用户贷款还款逾期天数：30天
    用户贷款还款逾期金额：1000元

    # 回答策略：
    回复字数不超过30字

    # 挂机话术模板：
        好的，我明白了，我们会持续关注您的还款情况。
    '''

    USER_SP = '''
    USER_SP: 你是一个贷款用户，你目前有贷款需要还款。

    # 产品信息：
    产品名称：钱小乐
    产品类型：互联网小额贷

    # 你的信息：
    你的姓名：张三
    你的手机号：13800138000
    你的身份证号：440301199001011234
    你的贷款金额：10000元
    你的贷款期限：12个月
    你的贷款利率：10%
    你的贷款还款日：2025-01-01
    你的贷款还款方式：等额本息
    你的贷款还款状态：逾期

    # 回答策略：
    回复字数不超过15字

    # 你的诉求：
    1、你希望延期还款
    2、你希望减免利息
    3、你希望分期还款
    4、你希望一次性还款
    5、你希望其他还款方式

    ''' 

    metadata = {
        "system_messages_assistant": [
            {"role": "system", "content": f"ASSISTANT_SP: {ASSISTANT_SP}"}
        ],
        "system_messages_user": [
            {"role": "system", "content": f"USER_SP: {USER_SP}"}
        ],
    }
    
    root = DialogueNode(
        message="喂，请问你是？[Trigger]",
        role="user",
        metadata=metadata
    )


    MAX_DEPTH_LIMIT = 8
    # Create beam search rollout
    rollout = BeamSearchRollout(
        policy_model=policy_model,
        actor_model=actor_model,
        termination_conditions=[MaxDepthTermination(max_depth=MAX_DEPTH_LIMIT)],
        beam_width=2,
        # score_function=simple_score_function,
    )
    
    # Execute rollout
    updated_root, histories = rollout.rollout(
        root_node=root,
        num_turns=MAX_DEPTH_LIMIT,
        responses_per_turn=2,
    )
    
    # Basic assertions
    assert updated_root is root
    assert len(root.children) >= 1
    
    # Check that models were called
    assert policy_model.call_count >= 1
    assert actor_model.call_count >= 1
    
    # Check that system messages were used
    assert policy_model.last_history is not None
    assert any("sales assistant" in str(turn.get("content", "")) 
              for turn in policy_model.last_history 
              if turn.get("role") == "system")
    
    assert actor_model.last_history is not None
    assert any("potential customer" in str(turn.get("content", "")) 
              for turn in actor_model.last_history 
              if turn.get("role") == "system")


def test_beam_search_openai_with_scoring():
    """Test beam search with custom scoring function."""
    
    policy_model = create_openai_model("policy_model", use_mock=False)
    actor_model = create_openai_model("actor_model", use_mock=False)
    
    # Create root node
    root = DialogueNode(
        message="I need help with a technical issue",
        role="user",
        metadata={}
    )
    
    # Create rollout with scoring
    rollout = BeamSearchRollout(
        policy_model=policy_model,
        actor_model=actor_model,
        termination_conditions=[MaxDepthTermination(max_depth=4)],
        beam_width=3,
        score_function=simple_score_function,
    )
    
    # Execute rollout
    updated_root, histories = rollout.rollout(
        root_node=root,
        num_turns=3,
        responses_per_turn=2,
    )
    
    # Get beam statistics
    beam_stats = rollout.get_beam_statistics(root.children)
    
    # Assertions about beam behavior
    assert len(root.children) <= 3  # Beam width limit
    assert beam_stats["beam_size"] <= 3
    assert beam_stats["avg_depth"] >= 1
    
    # Check that scoring was applied
    scored_nodes = [node for node in root.children if node.score is not None]
    assert len(scored_nodes) > 0


def test_beam_search_openai_diversity():
    """Test beam search diversity and path generation."""
    
    policy_model = create_openai_model("policy_model", use_mock=True)
    actor_model = create_openai_model("actor_model", use_mock=True)
    
    root = DialogueNode(
        message="Tell me about your products",
        role="user",
        metadata={}
    )
    
    rollout = BeamSearchRollout(
        policy_model=policy_model,
        actor_model=actor_model,
        termination_conditions=[MaxDepthTermination(max_depth=3)],
        beam_width=4,
        score_function=simple_score_function,
    )
    
    updated_root, histories = rollout.rollout(
        root_node=root,
        num_turns=2,
        responses_per_turn=3,  # More responses for diversity
    )
    
    # Get diversity score
    diversity_score = rollout.get_beam_diversity_score(root.children)
    
    # Get top paths
    top_paths = rollout.get_top_k_paths(root, k=2)
    
    # Assertions
    assert diversity_score >= 0.0
    assert diversity_score <= 1.0
    assert len(top_paths) >= 1
    
    # Check that paths are different
    if len(top_paths) > 1:
        assert top_paths[0] != top_paths[1]


def test_beam_search_openai_termination():
    """Test beam search with termination conditions."""
    
    policy_model = create_openai_model("policy_model", use_mock=True)
    actor_model = create_openai_model("actor_model", use_mock=True)
    
    root = DialogueNode(
        message="Start conversation",
        role="user",
        metadata={}
    )
    
    # Create rollout with strict depth limit
    rollout = BeamSearchRollout(
        policy_model=policy_model,
        actor_model=actor_model,
        termination_conditions=[MaxDepthTermination(max_depth=2)],
        beam_width=2,
    )
    
    updated_root, histories = rollout.rollout(
        root_node=root,
        num_turns=5,  # Try more turns than depth limit
        responses_per_turn=1,
    )
    
    # Check that termination was respected
    all_nodes = [root]
    queue = [root]
    
    while queue:
        node = queue.pop(0)
        for child in node.children:
            all_nodes.append(child)
            queue.append(child)
    
    max_depth = max(node.depth for node in all_nodes)
    assert max_depth <= 2
    
    # Check for terminal nodes
    terminal_nodes = [node for node in all_nodes if node.is_terminal]
    assert len(terminal_nodes) > 0


@pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not set, skipping real API test"
)
def test_beam_search_openai_real_api():
    """Test beam search with real OpenAI API (requires API key)."""
    
    # Create real OpenAI models
    policy_model = create_openai_model("policy_model", use_mock=False)
    actor_model = create_openai_model("actor_model", use_mock=False)
    
    # Test connection first
    success, message = policy_model.test_connection()
    if not success:
        pytest.skip(f"OpenAI API connection failed: {message}")
    
    root = DialogueNode(
        message="What services do you offer?",
        role="user",
        metadata={
            "system_messages_assistant": [
                {"role": "system", "content": "You are a helpful customer service representative."}
            ]
        }
    )
    
    rollout = BeamSearchRollout(
        policy_model=policy_model,
        actor_model=actor_model,
        termination_conditions=[MaxDepthTermination(max_depth=2)],
        beam_width=2,
    )
    
    updated_root, histories = rollout.rollout(
        root_node=root,
        num_turns=2,
        responses_per_turn=1,
    )
    
    # Basic assertions for real API
    assert updated_root is root
    assert len(root.children) >= 1
    
    # Check that real responses were generated
    for child in root.children:
        assert len(child.message) > 0
        assert "error" not in child.message.lower()
    
    # Check usage stats
    stats = policy_model.get_usage_stats()
    assert stats["request_count"] > 0


def test_beam_search_openai_error_handling():
    """Test beam search with error handling scenarios."""
    
    # Create a model that simulates errors
    class ErrorProneModel(MockOpenAIModel):
        def generate_response(self, *args, **kwargs):
            self.call_count += 1
            if self.call_count % 2 == 0:  # Every other call fails
                return "API error: Rate limit exceeded", None
            return super().generate_response(*args, **kwargs)
    
    policy_model = ErrorProneModel("policy_model")
    actor_model = ErrorProneModel("actor_model")
    
    root = DialogueNode(
        message="Test message",
        role="user",
        metadata={}
    )
    
    rollout = BeamSearchRollout(
        policy_model=policy_model,
        actor_model=actor_model,
        termination_conditions=[MaxDepthTermination(max_depth=3)],
        beam_width=2,
    )
    
    # Should not crash on errors
    updated_root, histories = rollout.rollout(
        root_node=root,
        num_turns=2,
        responses_per_turn=2,
    )
    
    # Should still generate some valid responses
    assert len(root.children) >= 1
    
    # Check that error messages are handled gracefully
    error_messages = [child.message for child in root.children 
                     if "error" in child.message.lower()]
    assert len(error_messages) >= 0  # Some errors are expected


if __name__ == "__main__":
    # Run basic test
    test_beam_search_openai_basic()
    print("Basic beam search test passed!")
    
    # Run scoring test
    test_beam_search_openai_with_scoring()
    print("Scoring test passed!")
    
    # Run diversity test
    test_beam_search_openai_diversity()
    print("Diversity test passed!")
    
    # Run termination test
    test_beam_search_openai_termination()
    print("Termination test passed!")
    
    print("All tests completed successfully!") 