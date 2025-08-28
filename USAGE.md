# Policy Agent 使用指南

## 概述

Policy Agent 是一个用于对话策略优化的训练框架，支持：

- **多种模型类型**：在线训练模型、仅推理模型、OpenAI API模型
- **灵活的Rollout策略**：Beam Search、Tree Search等
- **GRPO损失函数**：Group Relative Policy Optimization
- **DeepSpeed集成**：大模型高效训练
- **统一的模型接口**：易于扩展和使用

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 基本使用示例

#### 创建不同类型的模型

```python
from models import OnlineModel, InferenceModel, OpenAIModel
from transformers import AutoTokenizer, AutoModelForCausalLM

# 1. 在线训练模型
tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-small")
model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-small")

online_model = OnlineModel(
    name="policy_model",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=512
)

# 2. 仅推理模型
inference_model = InferenceModel(
    name="actor_model",
    model="microsoft/DialoGPT-medium",
    use_pipeline=True,
    max_new_tokens=512
)

# 3. OpenAI API模型
openai_model = OpenAIModel(
    name="gpt_assistant",
    model_name="gpt-3.5-turbo",
    api_key="your-api-key",
    max_tokens=512
)
```

#### 设置Rollout

```python
from rollouts import BeamSearchRollout, DialogueNode
from rollouts.base import MaxDepthTermination

# 创建终止条件
termination = MaxDepthTermination(max_depth=6)

# 创建rollout
rollout = BeamSearchRollout(
    policy_model=online_model,
    actor_model=inference_model,  # 可以使用不同的actor模型
    termination_conditions=[termination],
    beam_width=3
)

# 执行rollout
root_node = DialogueNode(
    message="Hello, how can you help me today?",
    role="user"
)

updated_root, conversations = rollout.rollout(
    root_node=root_node,
    num_turns=3,
    responses_per_turn=2
)
```

### 3. 训练示例

#### 使用完整训练脚本

```bash
# 基本训练（需要scenarios JSONL）
python train_grpo.py \
    --policy_model_name microsoft/DialoGPT-small \
    --scenarios_jsonl /abs/path/scenarios.jsonl \
    --num_epochs 3 \
    --batch_size 4 \
    --use_deepspeed \
    --zero_stage 2

# 使用不同的Actor模型
python train_grpo.py \
    --policy_model_name microsoft/DialoGPT-small \
    --actor_model_type inference \
    --actor_model_name microsoft/DialoGPT-medium \
    --use_deepspeed \
    --fp16

# 使用OpenAI作为Actor
python train_grpo.py \
    --policy_model_name microsoft/DialoGPT-small \
    --actor_model_type openai \
    --openai_api_key your-api-key \
    --openai_model gpt-3.5-turbo \
    --scenarios_jsonl /abs/path/scenarios.jsonl
```

#### 编程方式训练

```python
from training import GRPOTrainer
from training.deepspeed_utils import setup_deepspeed_config

# 创建DeepSpeed配置
deepspeed_config = setup_deepspeed_config(
    train_batch_size=16,
    train_micro_batch_size_per_gpu=2,
    learning_rate=1e-5,
    zero_stage=2,
    fp16_enabled=True
)

# 创建训练器
trainer = GRPOTrainer(
    policy_model=online_model,
    rollout=rollout,
    reward_function=None,  # 或者传入自定义UDF: fn(node, history) -> float
    tokenizer=tokenizer,
    deepspeed_config=deepspeed_config,
    output_dir="./training_outputs",
    use_wandb=True
)

# 创建训练数据
train_nodes = [
    DialogueNode("Explain machine learning", "user"),
    DialogueNode("What is Python programming?", "user"),
    # ... 更多训练样本
]

# 开始训练
results = trainer.train(
    train_root_nodes=train_nodes,
    num_epochs=3,
    num_turns=3,
    responses_per_turn=2,
    batch_size=4,
    kl_coef=0.1,
    clip_coef=0.2
)
```

## 高级功能

### 1. 自定义奖励函数（UDF）与Reward Model叠加

通过CLI传入两个可选函数（均为`module:function`格式），训练时将两者相加：

```bash
python train_grpo.py \
  --policy_model_name microsoft/DialoGPT-small \
  --scenarios_jsonl /abs/path/scenarios.jsonl \
  --reward_udf mypkg.my_rewards:user_defined_reward \
  --reward_model_fn mypkg.my_rewards:reward_model_score
```

两个函数签名均为：`(node, conversation_history) -> float`。

### 2. DeepSpeed配置

```python
from training.deepspeed_utils import setup_deepspeed_config, get_deepspeed_config_template

# 使用预设模板
config = setup_deepspeed_config(
    **get_deepspeed_config_template("large", use_offload=True)
)

# 或手动配置
config = setup_deepspeed_config(
    train_batch_size=32,
    train_micro_batch_size_per_gpu=1,
    learning_rate=2e-6,
    zero_stage=3,
    bf16_enabled=True,
    offload_optimizer=True,
    offload_param=True
)
```

### 3. 混合模型策略

```python
# Policy模型用于训练
policy_model = OnlineModel(name="policy", model=model, tokenizer=tokenizer)

# Actor模型用于生成多样化响应
actor_model = InferenceModel(name="actor", model="larger_model", use_pipeline=True)

# 参考模型用于KL正则化
reference_model = InferenceModel(name="ref", model="reference_model")

trainer = GRPOTrainer(
    policy_model=policy_model,     # 要训练的模型
    rollout=BeamSearchRollout(
        policy_model=policy_model, # 用于决策
        actor_model=actor_model    # 用于生成
    ),
    reference_model=reference_model, # 用于KL约束
    # ... 其他参数
)
```

## 模型架构说明

### 模型类型对比

| 模型类型 | 用途 | 特点 | 适用场景 |
|---------|------|------|----------|
| OnlineModel | 策略训练 | 支持梯度更新、DeepSpeed集成 | 主要的训练目标模型 |
| InferenceModel | 推理生成 | 仅推理、支持pipeline | Actor模型、参考模型 |
| OpenAIModel | API调用 | 通过API调用、支持异步 | 使用GPT等API模型 |

### 训练流程

1. **数据生成**：使用Rollout从对话起点生成多轮对话
2. **奖励计算**：为每个对话路径计算奖励
3. **损失计算**：使用GRPO损失函数计算策略梯度
4. **模型更新**：通过DeepSpeed进行高效的参数更新

### 关键组件

- **DialogueNode**: 对话树节点，存储消息和元数据
- **BaseRollout**: rollout基类，支持不同的搜索策略
- **GrpoLoss**: Group Relative Policy Optimization损失函数
- **GRPOTrainer**: 集成训练循环和组件管理

## 故障排除

### 常见问题

1. **模型加载失败**
   ```python
   # 检查模型是否存在
   from transformers import AutoTokenizer
   try:
       tokenizer = AutoTokenizer.from_pretrained("model_name")
   except:
       print("模型不存在或网络问题")
   ```

2. **DeepSpeed初始化失败**
   ```bash
   # 检查DeepSpeed版本
   pip show deepspeed
   
   # 重新安装
   pip uninstall deepspeed
   pip install deepspeed
   ```

3. **CUDA内存不足**
   ```python
   # 减少批次大小
   config = setup_deepspeed_config(
       train_micro_batch_size_per_gpu=1,
       zero_stage=3,
       offload_optimizer=True
   )
   ```

### 性能优化

1. **使用适当的ZeRO stage**：
   - Stage 0: 无优化
   - Stage 1: 优化器状态分片
   - Stage 2: 梯度分片
   - Stage 3: 参数分片

2. **启用混合精度**：
   - FP16: 更快但可能不稳定
   - BF16: 更稳定但需要新硬件

3. **调整批次大小**：
   - 全局批次大小 = 微批次大小 × GPU数量 × 梯度累积步数

## 更多示例

查看 `examples/` 目录中的更多示例：

- `model_architecture_example.py`: 模型架构演示
- `rollout_example.py`: Rollout系统演示
- `train_grpo.py`: 完整训练脚本

## 扩展开发

### 自定义模型类型

```python
from models.base import BaseModel, ModelType

class CustomModel(BaseModel):
    def __init__(self, name: str):
        super().__init__(name, ModelType.INFERENCE)
    
    def generate_response(self, conversation_history, **kwargs):
        # 实现自定义生成逻辑
        return "Custom response", None
```

### 自定义Rollout策略

```python
from rollouts.base import BaseRollout

class CustomRollout(BaseRollout):
    def rollout(self, root_node, num_turns=3, **kwargs):
        # 实现自定义rollout逻辑
        pass
```

## 贡献

欢迎贡献代码和改进建议！请遵循项目的代码风格和测试要求。
