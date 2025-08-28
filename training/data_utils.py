"""Training data processing utilities"""

from typing import Any, Dict, List, Optional, Tuple, Union
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import PreTrainedTokenizer

from ..rollouts.base import BaseRollout
from ..rollouts.dialogue_node import DialogueNode


class RolloutDataCollator:
    """Rolloutdata整理器 - 用于准备Trainingdata"""
    
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
        pad_to_multiple_of: Optional[int] = None,
        return_tensors: str = "pt",
    ):
        """Initializedata整理器
        
        Args:
            tokenizer: 分词器
            max_length: 最大序列长度
            pad_to_multiple_of: padding到此数字的倍数
            return_tensors: 返回的张量类型
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_to_multiple_of = pad_to_multiple_of
        self.return_tensors = return_tensors
        self.pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    
    def __call__(
        self,
        batch: List[Dict[str, Any]]
    ) -> Dict[str, torch.Tensor]:
        """整理批次data
        
        Args:
            batch: 批次数据列表，每个元素包含:
                - conversation_history: 对话历史
                - response: 响应文本
                - reward: 奖励值
                - group_id: 组ID
                - old_logprobs: 旧策略的logprobs (可选)
                
        Returns:
            整理后的批次字典
        """
        # 准备input文本
        input_texts = []
        full_texts = []
        rewards = []
        group_ids = []
        old_logprobs_list = []
        
        for item in batch:
            history = item["conversation_history"]
            response = item["response"]
            
            # 格式化对话
            input_text = self._format_conversation(history)
            full_text = input_text + response
            
            input_texts.append(input_text)
            full_texts.append(full_text)
            rewards.append(item["reward"])
            group_ids.append(item["group_id"])
            
            # Process旧logprobs
            if "old_logprobs" in item and item["old_logprobs"] is not None:
                old_logprobs_list.append(item["old_logprobs"])
            else:
                old_logprobs_list.append(None)
        
        # 编码input序列
        input_encodings = self.tokenizer(
            input_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
        )
        
        # 编码完整序列（package含response）
        full_encodings = self.tokenizer(
            full_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
        )
        
        # Create标签（用于Calculate损失的目标序列）
        labels = full_encodings.input_ids.clone()
        
        # CalculateresponseStart位置
        response_start_indices = []
        for input_text in input_texts:
            input_tokens = self.tokenizer.encode(input_text, add_special_tokens=False)
            response_start_indices.append(len(input_tokens))
        
        # Createattention mask用于只在response部分Calculate损失
        response_masks = torch.zeros_like(labels, dtype=torch.bool)
        for i, start_idx in enumerate(response_start_indices):
            response_masks[i, start_idx:] = True
        
        # Process旧logprobs
        old_logprobs = None
        if any(olp is not None for olp in old_logprobs_list):
            # 如果有旧logprobs，进行padding
            valid_old_logprobs = [olp for olp in old_logprobs_list if olp is not None]
            if valid_old_logprobs:
                old_logprobs = pad_sequence(
                    valid_old_logprobs, 
                    batch_first=True, 
                    padding_value=0.0
                )
                
                # 确保维度匹配
                if old_logprobs.shape[1] != labels.shape[1]:
                    target_length = labels.shape[1]
                    if old_logprobs.shape[1] < target_length:
                        # Pad
                        pad_size = target_length - old_logprobs.shape[1]
                        old_logprobs = torch.cat([
                            old_logprobs,
                            torch.zeros(old_logprobs.shape[0], pad_size)
                        ], dim=1)
                    else:
                        # Truncate
                        old_logprobs = old_logprobs[:, :target_length]
        
        result = {
            "input_ids": full_encodings.input_ids,
            "attention_mask": full_encodings.attention_mask,
            "labels": labels,
            "rewards": torch.tensor(rewards, dtype=torch.float),
            "group_ids": torch.tensor(group_ids, dtype=torch.long),
            "response_mask": response_masks,
            "response_start_indices": torch.tensor(response_start_indices, dtype=torch.long),
        }
        
        if old_logprobs is not None:
            result["old_logprobs"] = old_logprobs
        
        return result
    
    def _format_conversation(self, conversation_history: List[Dict[str, str]]) -> str:
        """Format conversation history into a text prompt for tokenization.
        
        Supports 'system' role by rendering it as a context prefix if tokenizer
        does not provide a chat template.
        """
        if hasattr(self.tokenizer, 'apply_chat_template'):
            try:
                return self.tokenizer.apply_chat_template(
                    conversation_history,
                    tokenize=False,
                    add_generation_prompt=True
                )
            except Exception:
                pass
        
        formatted = ""
        # System context first
        for turn in conversation_history:
            if turn.get("role") == "system":
                formatted += f"System: {turn['content']}\n"
        # Then render normal dialogue
        for turn in conversation_history:
            role = turn["role"]
            content = turn["content"]
            if role == "user":
                formatted += f"Human: {content}\n"
            elif role == "assistant":
                formatted += f"Assistant: {content}\n"
        
        formatted += "Assistant: "
        return formatted


def create_training_batch(
    rollout: BaseRollout,
    root_nodes: List[DialogueNode],
    num_turns: int = 3,
    responses_per_turn: int = 2,
    reward_function: Optional[callable] = None,
    **rollout_kwargs: Any
) -> List[Dict[str, Any]]:
    """Create training batch from rollout results
    
    Args:
        rollout: Rollout实例
        root_nodes: 根节点列表
        num_turns: 对话轮数
        responses_per_turn: 每轮响应数
        reward_function: 奖励计算函数
        **rollout_kwargs: rollout额外参数
        
    Returns:
        训练数据批次
    """
    batch_data = []
    
    for group_id, root_node in enumerate(root_nodes):
        # Executerollout
        updated_root, conversation_histories = rollout.rollout(
            root_node=root_node,
            num_turns=num_turns,
            responses_per_turn=responses_per_turn,
            **rollout_kwargs
        )
        
        # Compute rewards bottom-up so we can propagate to the first assistant turn
        if reward_function is not None:
            compute_rewards_from_tree(updated_root, reward_function, propagate_rewards=True)
        
        # Collect first assistant responses (children of root) and attach propagated rewards
        first_assistant_nodes = [child for child in (updated_root.children or []) if child.role == "assistant"]
        
        # Fallback: if no assistant child exists, skip this root
        if not first_assistant_nodes:
            continue
        
        for first_reply_node in first_assistant_nodes:
            # Conversation up to and including the first assistant reply
            conversation_history = first_reply_node.get_conversation_history()
            if len(conversation_history) < 2:
                continue
            input_history = conversation_history[:-1]
            first_response = conversation_history[-1]["content"]
            
            # Use propagated reward from descendants if available; otherwise, fall back
            reward = first_reply_node.metadata.get(
                "propagated_reward",
                first_reply_node.metadata.get("reward", 0.0)
            )
            
            # Old logprobs correspond to the first assistant reply
            old_logprobs = first_reply_node.logprobs
            
            batch_data.append({
                "conversation_history": input_history,
                "response": first_response,
                "reward": reward,
                "group_id": group_id,
                "old_logprobs": old_logprobs,
                "node_metadata": first_reply_node.metadata.copy(),
                "root_node_id": id(root_node),
            })
    
    return batch_data


def compute_rewards_from_tree(
    root_node: DialogueNode,
    reward_function: callable,
    propagate_rewards: bool = True
) -> None:
    """Calculate树中所有节点的奖励
    
    Args:
        root_node: 根节点
        reward_function: 奖励计算函数 (node, conversation_history) -> float
        propagate_rewards: 是否向上传播奖励给父节点
    """
    
    def _compute_recursive(node: DialogueNode) -> float:
        # 为当前节点Calculate奖励
        conversation_history = node.get_conversation_history()
        reward = reward_function(node, conversation_history)
        node.metadata["reward"] = reward
        
        # 递归Process子节点
        child_rewards = []
        for child in node.children:
            child_reward = _compute_recursive(child)
            child_rewards.append(child_reward)
        
        # 如果启用奖励传播，使用子节点奖励的平均值
        if propagate_rewards and child_rewards:
            propagated_reward = sum(child_rewards) / len(child_rewards)
            node.metadata["propagated_reward"] = propagated_reward
            return propagated_reward
        else:
            return reward
    
    _compute_recursive(root_node)


def create_comparison_pairs(
    batch_data: List[Dict[str, Any]],
    comparison_function: Optional[callable] = None
) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Create比较对用于排序学习
    
    Args:
        batch_data: 训练数据批次
        comparison_function: 比较函数，返回True如果第一个样本更好
        
    Returns:
        比较对列表 (better_sample, worse_sample)
    """
    if comparison_function is None:
        # 默认基于奖励比较
        comparison_function = lambda a, b: a["reward"] > b["reward"]
    
    pairs = []
    
    # 按组分组
    groups = {}
    for item in batch_data:
        group_id = item["group_id"]
        if group_id not in groups:
            groups[group_id] = []
        groups[group_id].append(item)
    
    # 在每组内Create比较对
    for group_id, group_items in groups.items():
        if len(group_items) < 2:
            continue
        
        # 排序以找到最佳和最差样本
        sorted_items = sorted(group_items, key=lambda x: x["reward"], reverse=True)
        
        # Create比较对
        for i in range(len(sorted_items)):
            for j in range(i + 1, len(sorted_items)):
                better_item = sorted_items[i]
                worse_item = sorted_items[j]
                
                if comparison_function(better_item, worse_item):
                    pairs.append((better_item, worse_item))
    
    return pairs


def prepare_reference_logprobs(
    batch_data: List[Dict[str, Any]],
    reference_model: Any,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 512
) -> List[Dict[str, Any]]:
    """使用参考modelCalculatelogprobs
    
    Args:
        batch_data: 训练数据批次
        reference_model: 参考模型
        tokenizer: 分词器
        max_length: 最大长度
        
    Returns:
        增强了参考logprobs的批次数据
    """
    enhanced_batch = []
    
    for item in batch_data.copy():
        conversation_history = item["conversation_history"]
        response = item["response"]
        
        # 格式化input
        input_text = RolloutDataCollator(tokenizer)._format_conversation(conversation_history)
        full_text = input_text + response
        
        # 编码
        encoding = tokenizer(
            full_text,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=max_length
        )
        
        # Calculate参考logprobs
        with torch.no_grad():
            if hasattr(reference_model, "get_logprobs"):
                ref_logprobs = reference_model.get_logprobs(
                    input_ids=encoding.input_ids,
                    attention_mask=encoding.attention_mask
                )
            else:
                # 使用model直接Forward pass
                outputs = reference_model(
                    input_ids=encoding.input_ids,
                    attention_mask=encoding.attention_mask
                )
                logits = outputs.logits
                ref_logprobs = torch.log_softmax(logits, dim=-1)
        
        # 添加到item中
        item["ref_logprobs"] = ref_logprobs.squeeze(0) if ref_logprobs.dim() > 1 else ref_logprobs
        enhanced_batch.append(item)
    
    return enhanced_batch
