"""
New model architecture example
Demonstrates how to use OnlineModel, InferenceModel and OpenAIModel for rollout and training
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from typing import Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from losses import GrpoLoss
from models import InferenceModel, OnlineModel, OpenAIModel
from models.base import BaseModel, ModelType
from rollouts import BeamSearchRollout, DialogueNode
from rollouts.base import MaxDepthTermination, RuleBasedTermination


class MockModel(BaseModel):
    """Mock model for demonstration"""

    def __init__(self, name: str, responses: Optional[List[str]] = None):
        super().__init__(name, ModelType.INFERENCE)
        self.responses = responses or [
            "That's an interesting question. Let me think about it.",
            "I'd be happy to help with that. Here's what I know:",
            "Great question! From my understanding:",
            "Let me provide some thoughts on this.",
        ]
        self.response_index = 0

    def generate_response(
        self,
        conversation_history: List[Dict[str, str]],
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        **kwargs,
    ) -> tuple[str, Optional[torch.Tensor]]:
        """Generateresponse"""
        response = self.responses[self.response_index % len(self.responses)]
        self.response_index += 1

        # Createmock logprobs
        num_tokens = len(response.split())
        logprobs = torch.randn(num_tokens) * 0.5 - 1.0

        return response, logprobs


def demonstrate_online_model():
    """DemonstrationOnlineModel - 可Trainingmodel"""
    print("\n=== OnlineModel Demonstration ===")

    try:
        # 使用一个小model进行Demonstration
        model_name = "microsoft/DialoGPT-small"  # 或者使用其他小型model

        print(f"加载model: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)

        # Setpad token
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # CreateOnlineModel
        online_model = OnlineModel(
            name="policy_model", model=model, tokenizer=tokenizer, max_new_tokens=100
        )

        print(f"model类型: {online_model.model_type}")
        print(f"是否为训练模式: {online_model.is_training}")

        # TestGenerate
        conversation = [{"role": "user", "content": "Hello, how are you?"}]

        response, logprobs = online_model.generate_response(conversation)
        print(f"User: {conversation[0]['content']}")
        print(f"Assistant: {response}")
        print(f"Logprobs形状: {logprobs.shape if logprobs is not None else 'None'}")

        # DemonstrationTraining模式切换
        online_model.train()
        print(f"切换到训练模式: {online_model.is_training}")

        online_model.eval()
        print(f"切换到评估模式: {online_model.is_training}")

    except Exception as e:
        print(f"OnlineModelDemonstration失败 (可能因为缺少model): {e}")
        print("使用Mockmodel替代...")

        mock_model = MockModel(
            "mock_online",
            [
                "Hello! I'm doing well, thank you for asking.",
                "How can I assist you today?",
                "I'm here to help with any questions you have.",
            ],
        )

        conversation = [{"role": "user", "content": "Hello, how are you?"}]
        response, logprobs = mock_model.generate_response(conversation)
        print(f"User: {conversation[0]['content']}")
        print(f"Assistant: {response}")


def demonstrate_inference_model():
    """DemonstrationInferenceModel - 仅推理model"""
    print("\n=== InferenceModel Demonstration ===")

    try:
        # Demonstration使用pipeline的推理model
        inference_model = InferenceModel(
            name="inference_model",
            model="microsoft/DialoGPT-small",  # 使用小model
            use_pipeline=True,
            max_new_tokens=100,
        )

        print(f"model类型: {inference_model.model_type}")
        print(f"使用pipeline: {inference_model.use_pipeline}")
        print(f"是否仅推理: {inference_model.is_inference_only}")

        # TestGenerate
        conversation = [
            {"role": "user", "content": "Tell me a joke about programming."}
        ]

        response, logprobs = inference_model.generate_response(conversation)
        print(f"User: {conversation[0]['content']}")
        print(f"Assistant: {response}")
        print(f"Logprobs: {logprobs}")  # 推理model通常不Returnlogprobs

        # GetmodelInfo
        model_info = inference_model.get_model_info()
        print(f"model信息: {model_info}")

    except Exception as e:
        print(f"InferenceModelDemonstration失败: {e}")
        print("使用Mockmodel替代...")

        mock_model = MockModel(
            "mock_inference",
            [
                "Why do programmers prefer dark mode? Because light attracts bugs!",
                "A programmer's favorite hangout place? The Foo Bar!",
                "Why don't programmers like nature? It has too many bugs.",
            ],
        )

        conversation = [
            {"role": "user", "content": "Tell me a joke about programming."}
        ]
        response, logprobs = mock_model.generate_response(conversation)
        print(f"User: {conversation[0]['content']}")
        print(f"Assistant: {response}")


def demonstrate_openai_model():
    """DemonstrationOpenAIModel - APImodel"""
    print("\n=== OpenAIModel Demonstration ===")

    # Note：需要SetOpenAI API密钥
    try:
        openai_model = OpenAIModel(
            name="gpt_assistant",
            model_name="gpt-3.5-turbo",
            # api_key="your-api-key-here",  # 实际使用时需要提供
            max_tokens=100,
            timeout=10.0,
        )

        print(f"model类型: {openai_model.model_type}")
        print(f"OpenAImodel: {openai_model.model_name}")

        # Testconnection（如果有API密钥）
        # success, message = openai_model.test_connection()
        # print(f"connectionTest: {success}, {message}")

        # 由于没有API密钥，我们模拟response
        print("注意: 需要OpenAI API密钥才能实际调用")

    except Exception as e:
        print(f"OpenAImodel创建失败: {e}")

    # 使用Mockmodel模拟OpenAIresponse
    print("使用Mockmodel模拟OpenAI响应...")
    mock_openai = MockModel(
        "mock_openai",
        [
            "I'm an AI assistant created by OpenAI. I'm here to help!",
            "I can assist with a wide range of topics and questions.",
            "How may I help you today?",
        ],
    )

    conversation = [{"role": "user", "content": "What can you do?"}]
    response, _ = mock_openai.generate_response(conversation)
    print(f"User: {conversation[0]['content']}")
    print(f"Assistant: {response}")


def demonstrate_rollout_with_different_models():
    """Demonstration使用不同model类型进行rollout"""
    print("\n=== 不同model类型的RolloutDemonstration ===")

    # Create不同类型的model
    policy_model = MockModel(
        "policy",
        [
            "Let me think step by step about this problem.",
            "Based on the context, I would suggest:",
            "Here's a comprehensive approach to consider:",
            "The key factors to consider are:",
        ],
    )

    actor_model = MockModel(
        "actor",
        [
            "That's a great question! Let me elaborate.",
            "I can provide more details on this topic.",
            "Here are some additional insights:",
            "Let me expand on this idea.",
        ],
    )

    # Create终止条件
    max_depth = MaxDepthTermination(max_depth=4)

    def quality_check(node: DialogueNode) -> bool:
        return len(node.message.split()) > 8  # 简单的质量Check

    quality_condition = RuleBasedTermination(quality_check, "sufficient_quality")

    # Createrollout
    rollout = BeamSearchRollout(
        policy_model=policy_model,
        actor_model=actor_model,
        termination_conditions=[max_depth, quality_condition],
        beam_width=2,
    )

    # Create根节点
    root = DialogueNode(
        message="I need help understanding machine learning concepts.", role="user"
    )

    print(f"开始rollout...")
    print(f"根节点: {root.message}")

    # Executerollout
    updated_root, conversation_histories = rollout.rollout(
        root_node=root, num_turns=2, responses_per_turn=2
    )

    # 显示result
    print(f"\n生成了 {len(conversation_histories)} 个对话分支:")

    for i, history in enumerate(conversation_histories):
        print(f"\n--- 分支 {i+1} ---")
        for turn in history:
            role_display = "🧑" if turn["role"] == "user" else "🤖"
            print(f"{role_display} {turn['role'].title()}: {turn['content']}")

    # 显示搜索统计
    stats = rollout.get_search_statistics(updated_root)
    print(f"\n搜索统计:")
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.2f}")
        else:
            print(f"  {key}: {value}")


def demonstrate_grpo_loss():
    """Demonstrate GRPO loss calculation"""
    print("\n=== GRPO损失计算Demonstration ===")

    # CreateGRPOLoss function
    grpo_loss = GrpoLoss()

    # 模拟data
    batch_size = 4
    seq_len = 10

    # 当前策略logprobs
    logprobs = torch.randn(batch_size, seq_len) * 0.5 - 1.0
    # 旧策略logprobs
    old_logprobs = torch.randn(batch_size, seq_len) * 0.5 - 1.0
    # 奖励
    rewards = torch.tensor([1.0, -0.5, 2.0, 0.5])
    # 组ID
    group_ids = torch.tensor([0, 0, 1, 1])
    # 掩码
    mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    print(f"输入形状:")
    print(f"  logprobs: {logprobs.shape}")
    print(f"  rewards: {rewards.shape}")
    print(f"  group_ids: {group_ids.shape}")

    # Calculate损失
    loss_outputs = grpo_loss(
        logprobs=logprobs,
        old_logprobs=old_logprobs,
        rewards=rewards,
        group_ids=group_ids,
        mask=mask,
        kl_coef=0.1,
        clip_coef=0.2,
    )

    print(f"\n损失输出:")
    for key, value in loss_outputs.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.item():.4f}")
        else:
            print(f"  {key}: {value}")


def demonstrate_reward_functions():
    """Demonstrate how to plug custom reward functions"""
    print("\n=== 奖励函数Demonstration ===")

    # CreateTest节点和对话历史
    test_cases = [
        {
            "node": DialogueNode(
                "That's a comprehensive and detailed explanation of machine learning algorithms.",
                "assistant",
            ),
            "history": [
                {"role": "user", "content": "Explain machine learning algorithms"},
                {
                    "role": "assistant",
                    "content": "That's a comprehensive and detailed explanation of machine learning algorithms.",
                },
            ],
        },
        {
            "node": DialogueNode("Sorry, I don't know much about that.", "assistant"),
            "history": [
                {"role": "user", "content": "What is deep learning?"},
                {
                    "role": "assistant",
                    "content": "Sorry, I don't know much about that.",
                },
            ],
        },
        {
            "node": DialogueNode(
                "Machine learning is a subset of AI that helps understand data patterns.",
                "assistant",
            ),
            "history": [
                {"role": "user", "content": "What is machine learning?"},
                {
                    "role": "assistant",
                    "content": "Machine learning is a subset of AI that helps understand data patterns.",
                },
            ],
        },
    ]

    # Example UDF
    def my_reward_udf(node, history):
        return min(len((node.message or "").split()) / 20.0, 2.0)

    print("\n--- CUSTOM UDF ---")
    for i, case in enumerate(test_cases):
        reward = my_reward_udf(case["node"], case["history"])
        print(f"Case {i+1}: {reward:.3f} - {case['node'].message[:50]}...")


def main():
    """主Demonstration函数"""
    print("新model架构综合Demonstration")
    print("=" * 60)

    # Demonstration不同model类型
    demonstrate_online_model()
    demonstrate_inference_model()
    demonstrate_openai_model()

    # Demonstrationrollout
    demonstrate_rollout_with_different_models()

    # DemonstrationGRPO损失
    demonstrate_grpo_loss()

    # Demonstration奖励函数
    demonstrate_reward_functions()

    print("\n" + "=" * 60)
    print("Demonstration完成!")

    print("\n使用说明:")
    print("1. OnlineModel - 用于可训练的策略model")
    print("2. InferenceModel - 用于仅推理的Actormodel")
    print("3. OpenAIModel - 用于OpenAI API集成")
    print("4. 所有model都实现了统一的ModelInterface")
    print("5. 可以混合使用不同类型的model进行rollout和训练")


if __name__ == "__main__":
    main()
