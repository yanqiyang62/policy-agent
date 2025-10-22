"""
Random Reward Function Module for GRPO Training

This module provides a simple random reward function that outputs
a random score between 0 and 1 for demonstration purposes.
"""

import random
import numpy as np
from typing import Dict, Any, Optional, Union
from rollouts.base import DialogueNode
import numpy as np, math


def random_reward_function(
    node: DialogueNode, context: Optional[str] = None, **kwargs
) -> float:
    """
    A simple random reward function that returns a random score between 0 and 1.

    This function is designed to be used as a reward function in GRPO training.
    It takes a response string and optionally a context string, and returns
    a random reward value.

    Args:
        response (str): The response text to evaluate
        context (Optional[str]): The context or prompt that generated the response
        **kwargs: Additional keyword arguments (ignored in this simple implementation)

    Returns:
        float: A random reward value between 0.0 and 1.0

    Example:
        >>> reward = random_reward_function("Hello, how are you?")
        >>> print(f"Reward: {reward}")
        Reward: 0.7342...
    """
    # Generate a random reward between 0 and 1
    reward = random.random()

    # Optional: Add some deterministic behavior based on response length
    # This makes the function slightly more interesting than pure random
    if node and node.role == "assistant":
        length_factor = min(len(node.message) / 400.0, 0.5)
        # Add a small deterministic component
        reward = (reward * 0.5) + (length_factor * 0.5)
        return reward
    else:
        return 0.0


def random_reward_function_with_metadata(
    response: str, context: Optional[str] = None, **kwargs
) -> Dict[str, Any]:
    """
    A random reward function that returns both the reward and metadata.

    This function provides additional information about how the reward
    was calculated, which can be useful for debugging and analysis.

    Args:
        response (str): The response text to evaluate
        context (Optional[str]): The context or prompt that generated the response
        **kwargs: Additional keyword arguments

    Returns:
        Dict[str, Any]: Dictionary containing reward and metadata

    Example:
        >>> result = random_reward_function_with_metadata("Hello world!")
        >>> print(f"Reward: {result['reward']}")
        >>> print(f"Response length: {result['metadata']['response_length']}")
        Reward: 0.8234...
        Response length: 12
    """
    # Calculate base reward
    base_reward = random.random()

    # Calculate metadata
    response_length = len(response) if response else 0
    has_common_words = any(
        word in (response or "").lower()
        for word in ["hello", "hi", "good", "bad", "yes", "no"]
    )

    # Adjust reward based on metadata
    length_factor = min(response_length / 1000.0, 0.2)
    word_factor = 0.1 if has_common_words else 0.0

    final_reward = (base_reward * 0.7) + (length_factor * 0.2) + (word_factor * 0.1)

    return {
        "reward": final_reward,
        "metadata": {
            "base_reward": base_reward,
            "response_length": response_length,
            "has_common_words": has_common_words,
            "length_factor": length_factor,
            "word_factor": word_factor,
            "final_reward": final_reward,
        },
    }


# Main function for compatibility with reward_udf parameter
def main():
    """Test the random reward functions."""
    test_responses = [
        "Hello, how are you?",
        "I don't know what to say.",
        "This is a very long response that contains many words and should get a different reward pattern.",
        "",
        "Yes, I agree with that statement.",
    ]

    print("Testing Random Reward Functions:")
    print("=" * 50)

    for i, response in enumerate(test_responses):
        print(f"\nTest {i+1}: '{response}'")

        # Test basic function
        reward1 = random_reward_function(response)
        print(f"  Basic function: {reward1:.4f}")

        # Test numpy function
        reward2 = random_reward_function_numpy(response, seed=42)
        print(f"  Numpy function: {reward2:.4f}")

        # Test metadata function
        result = random_reward_function_with_metadata(response)
        print(f"  Metadata function: {result['reward']:.4f}")
        print(f"    Length: {result['metadata']['response_length']}")
        print(f"    Has common words: {result['metadata']['has_common_words']}")

def response_length_center_reward_function(
    node: DialogueNode,
    context: Optional[str] = None,
    **kwargs
) -> float:
    """
    A reward function that gives higher scores to responses with length between 10 and 20.
    the highest score is at 15
    """
    def y(x):
        """
        分段指数函数：峰值在 x=15，区间 [1,200] 左右均单调递减。
        约束：y(15)=1，且 y(1)=y(200)=0.01
        支持标量、列表、numpy 数组输入。
        """
        left_span, right_span = 15 - 1, 200 - 15
        target = 0.01  # 两端的目标值
        k_left  = -math.log(target) / left_span
        k_right = -math.log(target) / right_span

        xa = np.asarray(x, dtype=float)
        y_left  = np.exp(-k_left  * (15 - xa))
        y_right = np.exp(-k_right * (xa - 15))
        yv = np.where(xa <= 15, y_left, y_right)
        return yv.item() if yv.shape == () else yv

    if not node or node.role != "assistant":
        return 0.0

    message = node.message.lower() if node.message else ""
    length = len(message)
    return y(length)



def quality_reward(
    node: DialogueNode, 
    context: Optional[str] = None,
    **kwargs
) -> float:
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
        "很好", "专业", "详细", "清楚", "满意",

    ]
    
    # Negative indicators (poor responses)
    negative_keywords = [
        "不知道", "不清楚", "不确定", "可能", "也许",
        "不行", "没办法", "不管", "随便", 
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
    
    # Role-specific rewardsq
    if node.role == "assistant":
        # Reward helpful assistant responses
        if any(word in message for word in ["我", "帮", "为您", "可以"]):
            reward += 0.3
    
    return max(reward, 0.0)  # Ensure non-negative

def ending_phrase_reward_function(
    node: DialogueNode,
    context: Optional[str] = None,
    **kwargs
) -> float:
    """
    A reward function that gives higher scores to assistant responses containing ending phrases.
    
    This function is designed to encourage the assistant to use appropriate ending phrases
    in conversations, which can help create more natural and polite dialogue endings.
    
    Args:
        node (DialogueNode): The dialogue node containing the response to evaluate
        context (Optional[str]): The context or prompt that generated the response
        **kwargs: Additional keyword arguments (ignored in this implementation)
    
    Returns:
        float: A reward value between 0.0 and 1.0, higher for responses with ending phrases
    
    Example:
        >>> node = DialogueNode(message="好的，再见！", role="assistant")
        >>> reward = ending_phrase_reward_function(node)
        >>> print(f"Reward: {reward}")
        Reward: 0.8
    """
    if not node:
        return 0.0
    
    message = node.message.lower() if node.message else ""
    
    # 定义结束语关键词列表
    ending_phrases = [
        # 中文结束语
        "再见", "拜拜", "下次见", "回头见", "再会", "告辞", "先走了", "先这样",
        "好的，再见", "好的，拜拜", "好的，下次见", "好的，先这样",
        "谢谢，再见", "谢谢，拜拜", "谢谢，先这样",
        "不客气", "不客气，再见", "不客气，拜拜", "不客气，先这样",
        "没问题，再见", "没问题，拜拜", "没问题，先这样",
        "好的，没问题，再见", "好的，没问题，拜拜", "好的，没问题，先这样",
        "那就这样", "那就这样吧", "那就这样，再见", "那就这样，先这样",
        "好的，那就这样", "好的，那就这样吧", "好的，那就这样，再见", "好的，那就这样，先这样",
        "祝你好运", "祝您愉快", "祝您顺利", "先挂了",
        "保重", "注意身体", "照顾好自己",
        "期待下次", "期待下次见面", "期待下次交流",
        "很高兴和您聊天", "很高兴和您交流", "很高兴认识您",
        "希望有帮助", "希望对您有帮助", "希望能帮到您",
        "如果还有其他问题", "如果还有其他问题，随时联系",
        "随时联系", "随时联系我", "随时可以联系我",
        "今天就到这里", "今天就聊到这里", "今天就先这样",
        "时间不早了", "时间不早了，再见", "时间不早了，先走了",
        
        # 英文结束语
        "goodbye", "bye", "bye bye", "see you", "see you later", "see you soon",
        "take care", "take care of yourself", "have a good day", "have a great day",
        "have a nice day", "have a wonderful day", "have a good evening",
        "have a good night", "sweet dreams", "sleep well",
        "talk to you later", "talk soon", "catch you later",
        "until next time", "until we meet again", "farewell",
        "thanks", "thank you", "thanks a lot", "thank you very much",
        "you're welcome", "my pleasure", "no problem", "no worries",
        "that's all", "that's it", "that's everything", "that's all for now",
        "i hope this helps", "hope this helps", "hope i could help",
        "let me know if you need anything else", "feel free to ask if you need help",
        "if you have any other questions", "if you need anything else",
        "i'm here if you need me", "i'm always here to help",
        "it was nice talking to you", "it was great talking to you",
        "nice chatting with you", "great chatting with you",
        "i enjoyed our conversation", "i enjoyed talking with you",
        "looking forward to our next chat", "looking forward to talking again",
        "have a good one", "have a good rest of your day",
        "enjoy your day", "enjoy the rest of your day",
        "best regards", "kind regards", "warm regards", "sincerely",
        "cheers", "all the best", "best wishes", "good luck"
    ]
    
    # 检查消息中是否包含结束语
    found_endings = []
    for phrase in ending_phrases:
        if phrase in message:
            found_endings.append(phrase)
    
    if not found_endings:
        # 没有找到结束语，给一个较低的随机分数
        return random.random() * 0.3
    
    # 根据找到的结束语数量和类型给分
    base_reward = 0.5  # 基础分数
    
    # 根据结束语数量增加分数
    ending_bonus = min(len(found_endings) * 0.1, 0.3)
    
    # 根据结束语类型给额外分数
    type_bonus = 0.0
    for ending in found_endings:
        if any(word in ending for word in ["再见", "bye", "goodbye", "see you"]):
            type_bonus += 0.1  # 直接告别类
        elif any(word in ending for word in ["谢谢", "thank", "不客气", "welcome"]):
            type_bonus += 0.05  # 感谢类
        elif any(word in ending for word in ["好的", "ok", "没问题", "no problem"]):
            type_bonus += 0.05  # 确认类
        elif any(word in ending for word in ["祝", "wish", "hope", "have a good"]):
            type_bonus += 0.1  # 祝福类
    
    # 限制额外分数
    type_bonus = min(type_bonus, 0.2)
    
    final_reward = base_reward + ending_bonus + type_bonus
    
    # 确保分数在0-1范围内
    return min(final_reward, 1.0)


def ending_phrase_reward_function_with_metadata(
    node: DialogueNode,
    context: Optional[str] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    An ending phrase reward function that returns both the reward and metadata.
    
    This function provides additional information about which ending phrases
    were found and how the reward was calculated.
    
    Args:
        node (DialogueNode): The dialogue node containing the response to evaluate
        context (Optional[str]): The context or prompt that generated the response
        **kwargs: Additional keyword arguments
    
    Returns:
        Dict[str, Any]: Dictionary containing reward and metadata
    
    Example:
        >>> node = DialogueNode(message="好的，再见！", role="assistant")
        >>> result = ending_phrase_reward_function_with_metadata(node)
        >>> print(f"Reward: {result['reward']}")
        >>> print(f"Found endings: {result['metadata']['found_endings']}")
        Reward: 0.7
        Found endings: ['好的', '再见']
    """
    if not node or node.role != 'assistant':
        return {
            "reward": 0.0,
            "metadata": {
                "found_endings": [],
                "ending_count": 0,
                "base_reward": 0.0,
                "ending_bonus": 0.0,
                "type_bonus": 0.0,
                "final_reward": 0.0
            }
        }
    
    message = node.message.lower() if node.message else ""
    
    # 使用相同的结束语列表
    ending_phrases = [
        "再见", "拜拜", "下次见", "回头见", "再会", "告辞", "先走了",
        "好的", "好的，再见", "好的，拜拜", "好的，下次见",
        "谢谢", "谢谢，再见", "谢谢，拜拜",
        "不客气", "不客气，再见", "不客气，拜拜",
        "没问题", "没问题，再见", "没问题，拜拜",
        "好的，没问题", "好的，没问题，再见",
        "那就这样", "那就这样吧", "那就这样，再见",
        "好的，那就这样", "好的，那就这样吧",
        "祝你好运", "祝您愉快", "祝您顺利",
        "保重", "注意身体", "照顾好自己",
        "期待下次", "期待下次见面", "期待下次交流",
        "很高兴和您聊天", "很高兴和您交流", "很高兴认识您",
        "希望有帮助", "希望对您有帮助", "希望能帮到您",
        "如果还有其他问题", "如果还有其他问题，随时联系",
        "随时联系", "随时联系我", "随时可以联系我",
        "今天就到这里", "今天就聊到这里", "今天就先这样",
        "时间不早了", "时间不早了，再见", "时间不早了，先走了",
        "goodbye", "bye", "bye bye", "see you", "see you later", "see you soon",
        "take care", "take care of yourself", "have a good day", "have a great day",
        "have a nice day", "have a wonderful day", "have a good evening",
        "have a good night", "sweet dreams", "sleep well",
        "talk to you later", "talk soon", "catch you later",
        "until next time", "until we meet again", "farewell",
        "thanks", "thank you", "thanks a lot", "thank you very much",
        "you're welcome", "my pleasure", "no problem", "no worries",
        "that's all", "that's it", "that's everything", "that's all for now",
        "i hope this helps", "hope this helps", "hope i could help",
        "let me know if you need anything else", "feel free to ask if you need help",
        "if you have any other questions", "if you need anything else",
        "i'm here if you need me", "i'm always here to help",
        "it was nice talking to you", "it was great talking to you",
        "nice chatting with you", "great chatting with you",
        "i enjoyed our conversation", "i enjoyed talking with you",
        "looking forward to our next chat", "looking forward to talking again",
        "have a good one", "have a good rest of your day",
        "enjoy your day", "enjoy the rest of your day",
        "best regards", "kind regards", "warm regards", "sincerely",
        "cheers", "all the best", "best wishes", "good luck"
    ]
    
    # 检查消息中是否包含结束语
    found_endings = []
    for phrase in ending_phrases:
        if phrase in message:
            found_endings.append(phrase)
    
    if not found_endings:
        return {
            "reward": random.random() * 0.3,
            "metadata": {
                "found_endings": [],
                "ending_count": 0,
                "base_reward": 0.0,
                "ending_bonus": 0.0,
                "type_bonus": 0.0,
                "final_reward": random.random() * 0.3
            }
        }
    
    # 计算奖励
    base_reward = 0.5
    ending_bonus = min(len(found_endings) * 0.1, 0.3)
    
    type_bonus = 0.0
    for ending in found_endings:
        if any(word in ending for word in ["再见", "bye", "goodbye", "see you"]):
            type_bonus += 0.1
        elif any(word in ending for word in ["谢谢", "thank", "不客气", "welcome"]):
            type_bonus += 0.05
        elif any(word in ending for word in ["好的", "ok", "没问题", "no problem"]):
            type_bonus += 0.05
        elif any(word in ending for word in ["祝", "wish", "hope", "have a good"]):
            type_bonus += 0.1
    
    type_bonus = min(type_bonus, 0.2)
    final_reward = min(base_reward + ending_bonus + type_bonus, 1.0)
    
    return {
        "reward": final_reward,
        "metadata": {
            "found_endings": found_endings,
            "ending_count": len(found_endings),
            "base_reward": base_reward,
            "ending_bonus": ending_bonus,
            "type_bonus": type_bonus,
            "final_reward": final_reward
        }
    }



if __name__ == "__main__":
    main()

