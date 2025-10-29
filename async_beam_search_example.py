#!/usr/bin/env python3
"""异步Beam Search使用示例"""

import asyncio
import time
from typing import List, Dict, Any, Optional, Tuple
import torch

from rollouts.beam_search import BeamSearchRollout
from rollouts.dialogue_node import DialogueNode
from rollouts.base import BaseRollout, TerminationCondition, MaxDepthTermination
from models.base import ModelType


class MockModel:
    """模拟模型，用于演示异步beam search"""
    
    def __init__(self, name: str, delay: float = 0.1):
        self._name = name
        self.delay = delay
    
    @property
    def name(self) -> str:
        """模型名称"""
        return self._name
    
    @property
    def model_type(self) -> ModelType:
        """模型类型"""
        return ModelType.INFERENCE
        
    def generate_response(self, conversation_history: List[Dict[str, str]], **kwargs) -> List[Tuple[str, Optional[torch.Tensor]]]:
        """模拟响应生成，包含网络延迟"""
        # 模拟网络延迟
        time.sleep(self.delay)
        
        # 获取对话历史
        last_message = conversation_history[-1]["content"] if conversation_history else "Hello"
        
        # 根据角色生成不同的响应
        if "assistant" in last_message.lower() or "help" in last_message.lower():
            responses = [
                "I'd be happy to help you with that!",
                "Let me assist you with your request.",
                "I can help you solve this problem.",
                "What specific information do you need?"
            ]
        else:
            responses = [
                "That's an interesting question. Let me think about it.",
                "I understand your concern. Here's what I think...",
                "Based on my knowledge, I would suggest...",
                "That's a great point. Let me elaborate..."
            ]
        
        # 返回指定数量的响应
        num_responses = kwargs.get('num_responses', 1)
        selected_responses = responses[:num_responses]
        
        return [(resp, None) for resp in selected_responses]


def score_function(node: DialogueNode) -> float:
    """简单的评分函数，基于消息长度和内容质量"""
    message = node.message.lower()
    
    # 基础分数
    score = len(node.message) * 0.1
    
    # 质量加分
    if "help" in message or "assist" in message:
        score += 2.0
    if "understand" in message or "think" in message:
        score += 1.5
    if "suggest" in message or "recommend" in message:
        score += 1.0
    
    # 避免过短或过长的回复
    if len(node.message) < 10:
        score -= 1.0
    if len(node.message) > 200:
        score -= 0.5
        
    return score


async def run_async_example():
    """运行异步beam search示例"""
    print("🚀 异步Beam Search示例")
    print("=" * 50)
    
    # 创建模拟模型
    policy_model = MockModel("Policy", delay=0.1)  # 100ms延迟
    actor_model = MockModel("Actor", delay=0.1)
    
    # 创建beam search实例
    beam_search = BeamSearchRollout(
        policy_model=policy_model,
        actor_model=actor_model,
        beam_width=3,  # 保持3个beam
        score_function=score_function,  # 使用评分函数
        termination_conditions=[
            MaxDepthTermination(max_depth=5)  # 最大深度5
        ]
    )
    
    # 创建根节点
    root_node = DialogueNode(
        message="Hello! I'm here to help you with any questions you might have.",
        role="assistant",
        depth=0
    )
    
    print(f"📝 根节点: {root_node.message}")
    print(f"🔧 配置: beam_width={beam_search.beam_width}, 网络延迟=100ms")
    print()
    
    # 运行异步beam search
    print("⏱️  开始异步beam search...")
    start_time = time.time()
    
    result_node, histories = await beam_search.rollout_async(
        root_node=root_node,
        num_turns=3,  # 3轮对话
        responses_per_turn=2,  # 每轮生成2个响应
        enable_thinking=False
    )
    
    end_time = time.time()
    total_time = end_time - start_time
    
    print(f"✅ 完成! 总耗时: {total_time:.2f}秒")
    print(f"📊 生成了 {len(histories)} 个对话分支")
    print()
    
    # 显示所有对话分支
    print("🗣️  生成的对话分支:")
    print("-" * 50)
    for i, history in enumerate(histories, 1):
        print(f"\n分支 {i}:")
        for turn in history:
            role_emoji = "👤" if turn["role"] == "user" else "🤖"
            print(f"  {role_emoji} {turn['role']}: {turn['content']}")
    
    # 显示树结构
    print(f"\n🌳 对话树结构:")
    print("-" * 50)
    root_node.visualize_tree()
    
    # 显示统计信息
    stats = beam_search.get_beam_statistics(result_node.get_leaf_nodes())
    print(f"\n📈 统计信息:")
    print(f"  - 总节点数: {stats.get('beam_size', 0)}")
    print(f"  - 平均深度: {stats.get('avg_depth', 0):.1f}")
    print(f"  - 最大深度: {stats.get('max_depth', 0)}")
    print(f"  - 多样性分数: {stats.get('diversity_score', 0):.3f}")
    
    return total_time, len(histories)


async def compare_sync_vs_async():
    """比较同步和异步版本的性能"""
    print("\n🔄 性能比较: 同步 vs 异步")
    print("=" * 50)
    
    # 创建模型
    policy_model = MockModel("Policy", delay=0.1)
    actor_model = MockModel("Actor", delay=0.1)
    
    # 创建beam search实例
    beam_search = BeamSearchRollout(
        policy_model=policy_model,
        actor_model=actor_model,
        beam_width=4,
        score_function=score_function
    )
    
    # 测试参数
    num_turns = 2
    responses_per_turn = 2
    
    print(f"测试配置: beam_width=4, num_turns={num_turns}, responses_per_turn={responses_per_turn}")
    print(f"预期请求数: ~{4 * num_turns * responses_per_turn}")
    print()
    
    # 测试同步版本
    print("🐌 运行同步版本...")
    root_node_sync = DialogueNode(
        message="Hello, how can I help you?",
        role="assistant",
        depth=0
    )
    
    start_time = time.time()
    result_sync, histories_sync = beam_search.rollout(
        root_node=root_node_sync,
        num_turns=num_turns,
        responses_per_turn=responses_per_turn
    )
    sync_time = time.time() - start_time
    
    # 测试异步版本
    print("🚀 运行异步版本...")
    root_node_async = DialogueNode(
        message="Hello, how can I help you?",
        role="assistant",
        depth=0
    )
    
    start_time = time.time()
    result_async, histories_async = await beam_search.rollout_async(
        root_node=root_node_async,
        num_turns=num_turns,
        responses_per_turn=responses_per_turn
    )
    async_time = time.time() - start_time
    
    # 显示结果
    print(f"\n📊 性能结果:")
    print(f"  同步版本: {sync_time:.2f}秒 ({len(histories_sync)} 分支)")
    print(f"  异步版本: {async_time:.2f}秒 ({len(histories_async)} 分支)")
    print(f"  加速比: {sync_time / async_time:.2f}x")
    print(f"  效率提升: {((sync_time - async_time) / sync_time) * 100:.1f}%")


async def main():
    """主函数"""
    print("🎯 Beam Search异步并发处理示例")
    print("=" * 60)
    
    try:
        # 运行基本示例
        await run_async_example()
        
        # 运行性能比较
        await compare_sync_vs_async()
        
        print(f"\n🎉 示例完成!")
        print(f"💡 提示: 异步版本在有多节点需要扩展时性能提升最明显")
        
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # 运行异步示例
    asyncio.run(main())
