"""Training data processing utilities"""

import asyncio
from typing import Any, Dict, List, Optional, Tuple, Union
import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import PreTrainedTokenizer

from rollouts.base import BaseRollout
from rollouts.dialogue_node import DialogueNode


class RolloutDataCollator:
    """Rollout data collator - for preparing training data"""
    
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
        pad_to_multiple_of: Optional[int] = None,
        return_tensors: str = "pt",
    ):
        """Initialize data collator
        
        Args:
            tokenizer: Tokenizer
            max_length: Maximum sequence length
            pad_to_multiple_of: Pad to multiple of this number
            return_tensors: Type of tensors to return
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_to_multiple_of = pad_to_multiple_of
        self.return_tensors = return_tensors
        self.pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    
    def __call__(
        self,
        batch: List[Dict[str, Any]],
        enable_thinking: bool = False
    ) -> Dict[str, torch.Tensor]:
        """Collate batch data
        
        Args:
            batch: List of batch data, each element contains:
                - conversation_history: Conversation history
                - response: Response text
                - reward: Reward value
                - group_id: Group ID
                - old_logprobs: Old policy logprobs (optional)
            enable_thinking: Whether to enable thinking mode in chat template
                
        Returns:
            Collated batch dictionary
        """
        # Prepare input texts
        input_texts = []
        full_texts = []
        rewards = []
        group_ids = []
        old_logprobs_list = []
        
        for item in batch:
            history = item["conversation_history"]
            response = item["response"]
            
            # Format conversation
            input_text = self._format_conversation(history, enable_thinking=enable_thinking)
            full_text = input_text + response
            
            input_texts.append(input_text)
            full_texts.append(full_text)
            rewards.append(item["reward"])
            group_ids.append(item["group_id"])
            
            # Process old logprobs
            if "old_logprobs" in item and item["old_logprobs"] is not None:
                old_logprobs_list.append(item["old_logprobs"])
            else:
                old_logprobs_list.append(None)
        
        # Encode full sequences (including response)
        full_encodings = self.tokenizer(
            full_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
        )
        prompt_encodings = self.tokenizer(
            input_texts,
            max_length=self.max_length,
        )
        
        # Create labels (target sequences for loss calculation)
        labels = full_encodings.input_ids.clone()
        # Mask out the prompt tokens for labels
        for i, prompt_ids in enumerate(prompt_encodings.input_ids):
            prompt_len = len(prompt_ids)
            labels[i, :prompt_len] = -100
        
        # Store formatted prompts for response logprob computation during training
        formatted_prompts = []
        old_logprobs_list = []
        for item in batch:
            formatted_prompt = self._format_conversation(item["conversation_history"], enable_thinking=enable_thinking)
            formatted_prompts.append(formatted_prompt)
            old_logprobs_list.append(item.get("old_logprobs"))
        
        # Process old logprobs from rollout time
        old_logprobs = None
        if any(olp is not None for olp in old_logprobs_list):
            valid_old_logprobs = [olp for olp in old_logprobs_list if olp is not None]
            if valid_old_logprobs:
                old_logprobs = pad_sequence(
                    valid_old_logprobs, 
                    batch_first=True, 
                    padding_value=0.0
                )
        
        result = {
            "input_ids": full_encodings.input_ids,
            "attention_mask": full_encodings.attention_mask,
            "labels": labels,
            "rewards": torch.tensor(rewards, dtype=torch.float),
            "group_ids": torch.tensor(group_ids, dtype=torch.long),
            "prompts": formatted_prompts,  # For computing current policy logprobs
            "responses": [item["response"] for item in batch],
        }
        
        if old_logprobs is not None:
            result["old_logprobs"] = old_logprobs
        
        return result
    
    def _format_conversation(self, conversation_history: List[Dict[str, str]], enable_thinking: bool = False) -> str:
        """Format conversation history into a text prompt for tokenization.
        
        Args:
            conversation_history: List of conversation turns
            enable_thinking: Whether to enable thinking mode in chat template
        
        Supports 'system' role by rendering it as a context prefix if tokenizer
        does not provide a chat template.
        """
        if hasattr(self.tokenizer, 'apply_chat_template'):
            try:
                return self.tokenizer.apply_chat_template(
                    conversation_history,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking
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


def execute_rollout_batch(
    rollout: BaseRollout,
    root_nodes: List[DialogueNode],
    num_turns: int = 3,
    responses_per_turn: int = 2,
    reward_function: Optional[callable] = None,
    use_async: bool = False,
    **rollout_kwargs: Any
) -> List[DialogueNode]:
    """Execute rollout on a batch of root nodes
    
    Args:
        rollout: Rollout instance
        root_nodes: List of root nodes
        num_turns: Number of dialogue turns
        responses_per_turn: Number of responses per turn
        reward_function: Reward calculation function
        use_async: Whether to use async rollout (if supported by rollout type)
        **rollout_kwargs: Additional rollout arguments
        
    Returns:
        List of updated root nodes after rollout
    """
    if use_async and hasattr(rollout, 'rollout_async'):
        # Use async rollout if supported
        # Note: rollout_async internally handles concurrency for beam expansion,
        # so we call it sequentially for each root_node to avoid double concurrency
        return asyncio.run(_execute_rollout_batch_async(
            rollout, root_nodes, num_turns, responses_per_turn, reward_function, **rollout_kwargs
        ))
    else:
        # Use synchronous rollout
        return _execute_rollout_batch_sync(
            rollout, root_nodes, num_turns, responses_per_turn, reward_function, **rollout_kwargs
        )


def _execute_rollout_batch_sync(
    rollout: BaseRollout,
    root_nodes: List[DialogueNode],
    num_turns: int = 3,
    responses_per_turn: int = 2,
    reward_function: Optional[callable] = None,
    **rollout_kwargs: Any
) -> List[DialogueNode]:
    """Execute rollout synchronously on a batch of root nodes"""
    updated_root_nodes = []
    
    for root_node in root_nodes:
        # Execute rollout
        updated_root, conversation_histories = rollout.rollout(
            root_node=root_node,
            num_turns=num_turns,
            responses_per_turn=responses_per_turn,
            **rollout_kwargs
        )
        
        # Compute rewards bottom-up so we can propagate to the first assistant turn
        if reward_function is not None:
            compute_rewards_from_tree(updated_root, reward_function, propagate_rewards=True)
        
        updated_root_nodes.append(updated_root)
    
    return updated_root_nodes


async def _execute_rollout_batch_async(
    rollout: BaseRollout,
    root_nodes: List[DialogueNode],
    num_turns: int = 3,
    responses_per_turn: int = 2,
    reward_function: Optional[callable] = None,
    **rollout_kwargs: Any
) -> List[DialogueNode]:
    """Execute rollout asynchronously on a batch of root nodes
    
    Note: rollout_async internally handles concurrency for beam expansion,
    so we call it sequentially for each root_node to avoid double concurrency.
    """
    updated_root_nodes = []
    
    # Call rollout_async sequentially for each root_node
    # The concurrency is handled inside rollout_async for beam expansion
    for root_node in root_nodes:
        try:
            # Execute async rollout (which internally handles concurrency)
            updated_root, conversation_histories = await rollout.rollout_async(
                root_node=root_node,
                num_turns=num_turns,
                responses_per_turn=responses_per_turn,
                **rollout_kwargs
            )
            
            # Compute rewards bottom-up so we can propagate to the first assistant turn
            if reward_function is not None:
                compute_rewards_from_tree(updated_root, reward_function, propagate_rewards=True)
            
            updated_root_nodes.append(updated_root)
        except Exception as e:
            print(f"Warning: Failed to execute rollout for root node: {e}")
            # Keep original node as fallback
            updated_root_nodes.append(root_node)
    
    return updated_root_nodes


def parse_rollout_data(
    updated_root_nodes: List[DialogueNode],
    original_root_nodes: Optional[List[DialogueNode]] = None
) -> List[Dict[str, Any]]:
    """Parse rollout results into training data
    
    Args:
        updated_root_nodes: List of root nodes after rollout
        original_root_nodes: Original root nodes (for root_node_id mapping)
        
    Returns:
        Training data batch
    """
    batch_data = []
    
    for group_id, updated_root in enumerate(updated_root_nodes):
        # Collect first assistant responses (children of root) and attach propagated rewards
        first_assistant_nodes = [child for child in (updated_root.children or []) if child.role == "assistant"]
        # Fallback: if no assistant child exists, skip this root
        if not first_assistant_nodes:
            continue
        for first_reply_node in first_assistant_nodes:
            # Conversation up to and including the first assistant reply.
            # Use assistant-oriented system messages for policy training.
            conversation_history = first_reply_node.get_conversation_history(
                system_messages_key="system_messages_assistant"
            )
            if len(conversation_history) < 2:
                continue
            input_history = conversation_history[:-1]
            first_response = conversation_history[-1]["content"]
            
            # Use propagated reward from descendants if available; otherwise, fall back
            reward = first_reply_node.metadata.get(
                "propagated_reward",
                first_reply_node.metadata.get("reward", 0.0)
            )
            
            # Old logprobs from rollout time policy (π_old from step 7)
            old_logprobs = first_reply_node.logprobs
            
            # Get original root node ID if available
            root_node_id = None
            if original_root_nodes and group_id < len(original_root_nodes):
                root_node_id = id(original_root_nodes[group_id])
            
            batch_data.append({
                "conversation_history": input_history,
                "response": first_response,
                "reward": reward,
                "group_id": group_id,
                "old_logprobs": old_logprobs,  # From rollout time policy
                "node_metadata": first_reply_node.metadata.copy(),
                "root_node_id": root_node_id,
            })
    
    return batch_data


def create_training_batch(
    rollout: BaseRollout,
    root_nodes: List[DialogueNode],
    num_turns: int = 3,
    responses_per_turn: int = 2,
    reward_function: Optional[callable] = None,
    **rollout_kwargs: Any
) -> List[Dict[str, Any]]:
    """Create training batch from rollout results (convenience method)
    
    Args:
        rollout: Rollout instance
        root_nodes: List of root nodes
        num_turns: Number of dialogue turns
        responses_per_turn: Number of responses per turn
        reward_function: Reward calculation function
        **rollout_kwargs: Additional rollout arguments
        
    Returns:
        Training data batch
    """
    # Execute rollout
    updated_root_nodes = execute_rollout_batch(
        rollout=rollout,
        root_nodes=root_nodes,
        num_turns=num_turns,
        responses_per_turn=responses_per_turn,
        reward_function=reward_function,
        **rollout_kwargs
    )
    
    # Parse rollout data
    batch_data = parse_rollout_data(updated_root_nodes, root_nodes)
    
    return batch_data


def compute_rewards_from_tree(
    root_node: DialogueNode,
    reward_function: callable,
    propagate_rewards: bool = True
) -> None:
    """Calculate rewards for all nodes in the tree
    
    Args:
        root_node: Root node
        reward_function: Reward calculation function (node, conversation_history) -> float
        propagate_rewards: Whether to propagate rewards upward to parent nodes
    """
    
    def _compute_recursive(node: DialogueNode) -> float:
        # Calculate reward for current node
        conversation_history = node.get_conversation_history()
        reward = reward_function(node, conversation_history)
        node.metadata["reward"] = reward
        
        # Recursively process child nodes
        child_rewards = []
        for child in node.children:
            child_reward = _compute_recursive(child)
            child_rewards.append(child_reward)
        
        # If reward propagation is enabled, use average of child rewards
        if propagate_rewards and child_rewards:
            # Include current node's reward in propagation calculation
            all_rewards = [reward] + child_rewards
            propagated_reward = sum(all_rewards) / len(all_rewards)
            node.metadata["propagated_reward"] = propagated_reward
            return propagated_reward
        else:
            return reward
    
    _compute_recursive(root_node)


def create_comparison_pairs(
    batch_data: List[Dict[str, Any]],
    comparison_function: Optional[callable] = None
) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Create comparison pairs for ranking learning
    
    Args:
        batch_data: Training data batch
        comparison_function: Comparison function, returns True if first sample is better
        
    Returns:
        List of comparison pairs (better_sample, worse_sample)
    """
    if comparison_function is None:
        # Default reward-based comparison
        comparison_function = lambda a, b: a["reward"] > b["reward"]
    
    pairs = []
    
    # Group by groups
    groups = {}
    for item in batch_data:
        group_id = item["group_id"]
        if group_id not in groups:
            groups[group_id] = []
        groups[group_id].append(item)
    
    # Create comparison pairs within each group
    for group_id, group_items in groups.items():
        if len(group_items) < 2:
            continue
        
        # Sort to find best and worst samples
        sorted_items = sorted(group_items, key=lambda x: x["reward"], reverse=True)
        
        # Create comparison pairs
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
    max_length: int = 512,
    enable_thinking: bool = False
) -> List[Dict[str, Any]]:
    """Calculate logprobs using reference model
    
    Args:
        batch_data: Training data batch
        reference_model: Reference model
        tokenizer: Tokenizer
        max_length: Maximum length
        enable_thinking: Whether to enable thinking mode in chat template
        
    Returns:
        Batch data enhanced with reference logprobs
    """
    enhanced_batch = []
    
    for item in batch_data.copy():
        conversation_history = item["conversation_history"]
        response = item["response"]
        
        # Format input
        input_text = RolloutDataCollator(tokenizer)._format_conversation(conversation_history, enable_thinking=enable_thinking)
        full_text = input_text + response
        
        # Encode
        encoding = tokenizer(
            full_text,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=max_length
        )
        
        # Calculate reference logprobs
        with torch.no_grad():
            if hasattr(reference_model, "get_logprobs"):
                ref_logprobs = reference_model.get_logprobs(
                    input_ids=encoding.input_ids,
                    attention_mask=encoding.attention_mask
                )
            else:
                # Use model direct forward pass
                outputs = reference_model(
                    input_ids=encoding.input_ids,
                    attention_mask=encoding.attention_mask
                )
                logits = outputs.logits
                ref_logprobs = torch.log_softmax(logits, dim=-1)
        
        # Add to item
        item["ref_logprobs"] = ref_logprobs.squeeze(0) if ref_logprobs.dim() > 1 else ref_logprobs
        enhanced_batch.append(item)
    
    return enhanced_batch
