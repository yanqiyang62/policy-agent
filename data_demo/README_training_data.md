# Training Data Format Guide

## New Feature: Direct Conversation History Loading

This update adds support for loading training data directly from conversation histories, allowing you to:

1. Use `system_messages_user` instead of `system_messages_assistant`
2. Include full conversation history up to the current turn
3. Skip the scenario-based data generation step

## Data Format

### JSONL Format
Each line should be a JSON object with the following structure:

```json
{
  "conversation_history": [
    {"role": "user", "content": "用户消息"},
    {"role": "assistant", "content": "助手回复"},
    {"role": "user", "content": "用户继续对话"}
  ],
  "system_messages_user": [
    {"role": "system", "content": "Customer Persona - role: 客户角色; ..."}
  ],
  "system_messages_assistant": [
    {"role": "system", "content": "你是一位专业的客服代表..."}
  ],
  "metadata": {
    "scenario_id": "example_01",
    "category": "customer_service"
  }
}
```

### Fields

- **`conversation_history`** (required): List of conversation messages
  - Each message must have `role` ("user" or "assistant") and `content`
  - System messages in the history are automatically filtered out during tree building
  
- **`system_messages_user`** (optional): System messages for user persona
  - Used when `--use_user_system_messages` flag is set
  
- **`system_messages_assistant`** (optional): System messages for assistant persona
  - Used by default (when `--use_user_system_messages` is not set)
  
- **`metadata`** (optional): Additional metadata for the conversation

## Usage

### Basic Usage with User System Messages

```bash
python train_grpo.py \
  --training_data_jsonl ./data_demo/training_conversations.jsonl \
  --use_user_system_messages \
  --policy_model_name Qwen/Qwen2.5-1.5B-Instruct \
  --num_turns 1 \
  --batch_size 4 \
  --learning_rate 1e-5
```

### Using Assistant System Messages (Default)

```bash
python train_grpo.py \
  --training_data_jsonl ./data_demo/training_conversations.jsonl \
  --policy_model_name Qwen/Qwen2.5-1.5B-Instruct \
  --num_turns 1 \
  --batch_size 4 \
  --learning_rate 1e-5
```

### Backward Compatibility: Using Scenario Files

The original scenario-based approach still works:

```bash
python train_grpo.py \
  --scenarios_jsonl ./data_demo/scenarios.jsonl \
  --policy_model_name Qwen/Qwen2.5-1.5B-Instruct \
  --num_turns 1 \
  --batch_size 4
```

## Key Differences

### Old Approach (Scenario-based)
- Data: `scenarios.jsonl` with `trigger_utterances`
- System messages: Always uses `system_messages_assistant`
- Root node: Created from `trigger_utterances[0]`

### New Approach (Conversation-based)
- Data: `training_conversations.jsonl` with `conversation_history`
- System messages: Choose between `system_messages_user` or `system_messages_assistant`
- Root node: Built from entire conversation history
- More flexible: Supports multi-turn conversations as input

## Example Data Files

See `training_conversations_example.jsonl` for example data format.

## Implementation Details

1. The conversation history is parsed and built into a dialogue tree
2. System messages are extracted and attached to the root node's metadata
3. The flag `--use_user_system_messages` determines which system messages to use
4. During rollout, the appropriate system messages are prepended based on the current role

## Benefits

- **More Control**: Directly specify conversation context
- **Flexible Training**: Train on partial conversations or multi-turn dialogues
- **User-centric**: Optionally use user persona system messages for generation
- **Simpler Pipeline**: Skip scenario configuration step for direct data loading


