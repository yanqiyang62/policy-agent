# Policy Agent

一个灵活的对话策略优化框架，支持多种模型类型、rollout方法和Group Relative Policy Optimization (GRPO)训练。

## 🚀 新架构特性

- **统一模型接口**：支持在线训练模型、仅推理模型、OpenAI API模型
- **DeepSpeed集成**：高效的大模型训练支持 
- **灵活的Rollout系统**：Beam Search、Tree Search等多种策略
- **GRPO损失函数**：组相对策略优化，提升训练效果
- **混合模型策略**：可以组合使用不同类型的模型

## 📦 安装

### 环境要求

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.8+ (可选，用于GPU训练)

### 安装依赖

```bash
git clone <repository-url>
cd policy-agent
pip install -r requirements.txt
```

## 🎯 快速开始

### 基本使用示例

```python
from models import OnlineModel, InferenceModel
from rollouts import BeamSearchRollout, DialogueNode
from training import GRPOTrainer
from transformers import AutoTokenizer, AutoModelForCausalLM

# 1. 创建模型
tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-small")
model = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-small")

policy_model = OnlineModel(
    name="policy",
    model=model, 
    tokenizer=tokenizer
)

# 2. 设置rollout
rollout = BeamSearchRollout(
    policy_model=policy_model,
    beam_width=3
)

# 3. 创建训练器
def my_reward_udf(node, conversation_history):
    # Example UDF: simple length-based reward
    return min(len(node.message.split()) / 20.0, 2.0)

trainer = GRPOTrainer(
    policy_model=policy_model,
    rollout=rollout,
    reward_function=my_reward_udf,   # or None
    tokenizer=tokenizer
)

# 4. 训练
train_nodes = [
    DialogueNode("Hello, how can you help me?", "user"),
    DialogueNode("Explain machine learning", "user"),
    # ... 更多训练样本
]

results = trainer.train(
    train_root_nodes=train_nodes,
    num_epochs=3,
    batch_size=4
)
```

### 使用训练脚本

```bash
# Basic training (scenarios JSONL required)
python train_grpo.py \
    --policy_model_name microsoft/DialoGPT-small \
    --scenarios_jsonl /abs/path/scenarios.jsonl \
    --num_epochs 3 \
    --batch_size 4 \
    --use_deepspeed \
    --zero_stage 2

# Different actor model
python train_grpo.py \
    --policy_model_name microsoft/DialoGPT-small \
    --actor_model_type inference \
    --actor_model_name microsoft/DialoGPT-medium \
    --scenarios_jsonl /abs/path/scenarios.jsonl \
    --use_deepspeed

# OpenAI API actor
python train_grpo.py \
    --policy_model_name microsoft/DialoGPT-small \
    --actor_model_type openai \
    --openai_api_key your-api-key \
    --openai_model gpt-3.5-turbo \
    --scenarios_jsonl /abs/path/scenarios.jsonl
```

Optional reward function flags:

```bash
# Sum of UDF + reward model function (both signatures: (node, history) -> float)
python train_grpo.py \
  --policy_model_name microsoft/DialoGPT-small \
  --scenarios_jsonl /abs/path/scenarios.jsonl \
  --reward_udf mypkg.my_rewards:user_defined_reward \
  --reward_model_fn mypkg.my_rewards:reward_model_score
```

## 🏗️ 架构说明

### 模型类型

| 模型类型 | 描述 | 用途 |
|---------|------|------|
| `OnlineModel` | 支持训练更新的模型 | 策略模型训练 |
| `InferenceModel` | 仅推理模型 | Actor模型、参考模型 |
| `OpenAIModel` | OpenAI API模型 | 使用GPT系列模型 |

### 核心组件

- **DialogueNode**: 对话树节点，存储消息和元数据
- **BaseRollout**: rollout基类，支持多种搜索策略
- **GrpoLoss**: Group Relative Policy Optimization损失函数  
- **GRPOTrainer**: 集成训练循环和DeepSpeed支持

### 训练流程

1. **数据生成**: 使用rollout从对话起点生成多轮对话树
2. **奖励计算**: 为每个对话路径计算质量奖励
3. **损失计算**: 使用GRPO损失函数优化策略
4. **模型更新**: 通过DeepSpeed高效更新参数

## 📖 详细文档

- [使用指南](USAGE.md) - 详细的使用说明和API文档
- [示例代码](examples/) - 各种使用场景的示例代码
- [训练脚本](train_grpo.py) - 完整的命令行训练工具

## 🔧 高级功能

### DeepSpeed集成

```python
from training.deepspeed_utils import setup_deepspeed_config

config = setup_deepspeed_config(
    train_batch_size=16,
    zero_stage=2,
    fp16_enabled=True,
    offload_optimizer=True
)

trainer = GRPOTrainer(
    # ... 其他参数
    deepspeed_config=config
)
```

### 自定义奖励函数

```python
def custom_reward_function(node, conversation_history):
    message = node.message.lower()
    
    # 基于长度和质量的奖励计算
    length_reward = min(len(message.split()) / 20.0, 2.0)
    quality_keywords = ["helpful", "detailed", "clear"]
    keyword_reward = sum(1.0 for kw in quality_keywords if kw in message)
    
    return length_reward + keyword_reward

trainer = GRPOTrainer(
    # ... 其他参数  
    reward_function=custom_reward_function
)
```

### 混合模型策略

```python
# 不同模型担任不同角色
policy_model = OnlineModel(...)      # 要训练的策略模型
actor_model = InferenceModel(...)    # 用于生成的Actor模型  
reference_model = InferenceModel(...) # 用于KL约束的参考模型

rollout = BeamSearchRollout(
    policy_model=policy_model,
    actor_model=actor_model  # 使用更强的模型生成
)

trainer = GRPOTrainer(
    policy_model=policy_model,
    rollout=rollout,
    reference_model=reference_model,  # KL正则化
    # ... 其他参数
)
```

## 📊 性能优化

### 内存优化

- 使用DeepSpeed ZeRO Stage 2/3进行参数分片
- 启用FP16/BF16混合精度训练
- 使用梯度检查点减少激活内存

### 计算优化

- 调整批次大小和梯度累积步数
- 使用适当的学习率和预热策略
- 启用CPU offload缓解显存压力

## 🚦 示例运行

运行内置示例：

```bash
# 模型架构演示
python examples/model_architecture_example.py

# Rollout系统演示  
python examples/rollout_example.py
```

## 🤝 贡献

欢迎贡献代码和改进建议！

1. Fork项目
2. 创建功能分支 (`git checkout -b feature/amazing-feature`)
3. 提交更改 (`git commit -m 'Add amazing feature'`)
4. 推送分支 (`git push origin feature/amazing-feature`)
5. 创建Pull Request

## 📄 许可证

本项目使用MIT许可证 - 详见 [LICENSE](LICENSE) 文件

## 🆘 支持

如果您遇到问题或有疑问：

- 查看 [使用指南](USAGE.md)
- 查看 [示例代码](examples/)
- 提交 [Issue](../../issues)

## ⭐ 致谢

感谢所有为本项目做出贡献的开发者！

---

**注意**: 使用OpenAI API功能需要有效的API密钥。DeepSpeed功能需要兼容的GPU环境。