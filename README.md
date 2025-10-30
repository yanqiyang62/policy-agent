# Policy Agent

一个灵活的对话策略优化框架，支持多种模型类型、rollout方法和Group Relative Policy Optimization (GRPO)训练。

## 🚀 新架构特性

- **统一模型接口**：支持在线训练模型、仅推理模型、OpenAI API模型
- **DeepSpeed集成**：高效的大模型训练支持 
- **灵活的Rollout系统**：Beam Search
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



###rollout模式

- **作用**：在训练前为每个对话起点生成多候选回复/对话树，常用 `beam_search`，再据此计算奖励并进行 GRPO 更新。
- **两种运行形态**：
  - 同进程模式（默认）：训练进程内直接生成。
  - 分离模式（vLLM 服务）：推理由独立的 vLLM 服务承担，训练端通过 HTTP 调用，适合多卡/异构或远端推理，加速 rollouts。

**分离模式使用说明（必须先启动 vLLM 服务）**

1) 启动 vLLM 服务（任选其一脚本）：

- `scripts/start_vllm_server4rollout.sh`（单卡示例，端口默认 `8887`）
- `scripts/start_vllm_server4rollout_tp2.sh`（多卡张量并行示例）
- `scripts/start_vllm_server4rollout_14B.sh`（14B 模型示例）

示例：

```bash
bash scripts/start_vllm_server4rollout.sh
```

提示：请确保 vLLM 中加载的模型路径与训练使用的策略模型一致，这样训练过程中才能进行参数热更新并获得更稳定的 KL 约束行为。

2) 训练端开启 vLLM rollouts：

```bash
python train_grpo.py \
  --policy_model_name "/data6/models/Qwen3-1.7B-nothink" \
  --rollout_use_vllm \
  --rollout_vllm_base_url "http://localhost:8887" \
  # 其他训练参数...
```

如果 vLLM 服务在远端主机，请将 `--rollout_vllm_base_url` 改为远端地址，例如：`http://10.150.104.32:8887`。

**性能对比（同步 vs 异步 Rollout）**

测试配置：Qwen3-8B, 4个节点, 每个turn 16个回复, 1个turn。

- **同步 Rollout（Sync）**：25.03 秒
- **异步 Rollout（Async）**：13.96 秒

异步 Rollout 相比同步版本性能提升约 **44%**，通过并行处理多个请求显著减少了等待时间。建议在使用 vLLM 服务或 OpenAI API 时启用 `--use_async_remote_vllm_rollout` 参数以获得更好的训练效率。
# TODO 添加/测试 第三方接口的异步模式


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

### 🧭 训练流水线（GRPO）详解

以下流程对应 `train_grpo.py`、`training/trainer.py`、`training/data_utils.py`、`losses/grpo.py` 以及 `rollouts/*`：

- 数据与组件初始化（train_grpo.py）
  - 解析命令行参数：模型、rollout 策略（`beam_search`）、`--num_turns`（每次 rollout 对话轮数，默认 3）、`--responses_per_turn`（每轮生成的候选数）、`--beam_width`、`--max_depth`、`--kl_coef`、`--clip_coef`、DeepSpeed 与日志参数等。
  - 加载策略模型为 `OnlineModel`；可选加载参考模型（用于 KL 正则）；根据 `--actor_model_type` 创建 actor（可与策略相同、推理模型或 OpenAI 模型）。
  - 构建 `Rollout`：
    - Beam Search：`BeamSearchRollout(policy_model, actor_model, beam_width, termination_conditions, generation_config)`。
    - 终止条件默认包含：最大深度（`MaxDepthTermination`）+ 基于规则的会话完成检测。
  - 奖励函数：可通过 `--reward_udf` 与 `--reward_model_fn` 同时提供（签名均为 `(node, history) -> float`），在 `GRPOTrainer` 中按“求和”组合。

- Rollout 生成（training/data_utils.py → create_training_batch）
  - 对每个训练 root（`DialogueNode(role="user")`）调用 `rollout.rollout(root, num_turns, responses_per_turn)` 构建对话树。
  - Beam Search 每一轮：扩展当前 beam 中的节点，打分并保留 top-`beam_width`（默认打分函数为启发式；如需按奖励选 beam，可自定义 `score_function` 传入 `BeamSearchRollout`）。
  - 终止条件在节点扩展前后检查；如果全部节点终止会提前结束，无需跑满 `num_turns`。

- 奖励计算与向上传播（training/data_utils.py → compute_rewards_from_tree）
  - 对树中所有节点以 `(node, history)` 计算奖励，写入 `node.metadata["reward"]`。
  - 若 `propagate_rewards=True`（默认）：将子节点奖励取均值回传到父节点 `metadata["propagated_reward"]`，用于“首轮回复”的监督信号。

- 训练样本选择（create_training_batch）
  - 仅选择每个 root 的“首个 assistant 回复”（root 的子节点且 `role=="assistant"`）作为训练样本。
  - 样本内容：
    - `conversation_history`：从 root 到该首答之前的对话（不含该回复）。
    - `response`：该首答文本。
    - `reward`：优先取 `propagated_reward`，否则回落到本节点 `reward`。
    - `old_logprobs`：生成该首答时的 token 级对数概率（从节点 `logprobs` 带入）。
    - `group_id`：同一批内不同 root 的分组 id，用于组内标准化优势。

- 批数据整理（RolloutDataCollator）
  - 将 `conversation_history` 格式化为提示（若 tokenizer 提供 `apply_chat_template` 则优先使用），拼接回复得到完整序列；构造 `labels`。
  - 生成 `response_mask`，仅在回复 token 区间计算损失。
  - 对齐可选的 `old_logprobs`（pad/truncate 到与标签一致的长度）。

- 前向/损失（GRPO，losses/grpo.py）
  - 计算当前策略 `logprobs`；若配置参考策略且 `kl_coef>0`，计算 `ref_logprobs` 并使用无偏 KL 估计（Schulman, 2020）。
  - 组内标准化优势（Group-Standardized Advantage）：对同组样本的 `rewards` 做标准化得到 `advantages`。
  - PPO 风格裁剪：按 token 计算 `ratio = exp(logprobs - old_logprobs)`，与 `advantages` 相乘并裁剪，掩码到回复 token 后对序列取均值，再对组取均值。
  - KL 正则（可选）：对 token 级 KL 做掩码均值并按 `kl_coef` 加到目标上。

- 反传与更新
  - `policy_model.backward(loss)` 与 `policy_model.step()` 完成一次参数更新；支持 DeepSpeed ZeRO 与混合精度配置。

- 评估（_evaluate）
  - 在 eval roots 上执行同样的 rollout 与奖励计算，统计叶子节点奖励的均值/方差/极值，并打印少量会话样本。

### 🔑 关键超参数

- 生成与搜索：
  - `--num_turns`：每次 rollout 的对话轮数（默认 3），可能因终止条件提前结束。
  - `--responses_per_turn`：每轮扩展时每个节点生成的候选回复数。
  - `--beam_width`：Beam Search 的 beam 大小。
  - `--max_depth`：对话树最大深度（终止条件之一）。
- 损失与正则：
  - `--kl_coef`：参考策略 KL 正则系数。
  - `--clip_coef`：PPO 裁剪系数（epsilon）。
- 奖励来源：
  - `--reward_udf` 与 `--reward_model_fn` 可同时提供，二者输出相加。

### 🧪 自定义 Beam 排序（按奖励）

默认 `BeamSearchRollout` 不再提供内置打分；如果未提供 `score_function`，会退化为“无排序的 BFS 风格遍历”（仍可用 `beam_width` 限幅）。若希望“每步按奖励选 top-N 作为 beams”，可以：

```python
def score_by_reward(node):
    # Assume you compute reward on-the-fly, or prefill node.metadata["reward"]
    # Fallback to 0.0 if not available
    return float(node.metadata.get("reward", 0.0))

rollout = BeamSearchRollout(
    policy_model=policy_model,
    actor_model=actor_model,
    beam_width=3,
    score_function=score_by_reward,
)
```

或在 rollout 前先通过自定义逻辑给节点设定 `node.score`/`metadata["quality_score"]` 以覆盖默认排序。

### 🧰 常用命令与参数示例

```bash
# 基本训练（需提供场景 JSONL）
python train_grpo.py \
  --policy_model_name microsoft/DialoGPT-small \
  --scenarios_jsonl /abs/path/scenarios.jsonl \
  --num_epochs 3 \
  --batch_size 4 \
  --num_turns 3 \
  --responses_per_turn 2 \
  --rollout_type beam_search \
  --beam_width 3 \
  --max_depth 6 \
  --kl_coef 0.1 \
  --clip_coef 0.2

# 使用参考策略进行 KL 正则
python train_grpo.py \
  --policy_model_name policy/ckpt \
  --reference_model_name reference/ckpt \
  --scenarios_jsonl /abs/path/scenarios.jsonl \
  --kl_coef 0.2

# 指定奖励函数（UDF + 模型）并叠加
python train_grpo.py \
  --policy_model_name microsoft/DialoGPT-small \
  --scenarios_jsonl /abs/path/scenarios.jsonl \
  --reward_udf mypkg.my_rewards:user_defined_reward \
  --reward_model_fn mypkg.my_rewards:reward_model_score

# 指定 actor 类型
python train_grpo.py \
  --policy_model_name microsoft/DialoGPT-small \
  --actor_model_type inference \
  --actor_model_name microsoft/DialoGPT-medium \
  --scenarios_jsonl /abs/path/scenarios.jsonl

# OpenAI 作为 actor（仅生成，不训练）
python train_grpo.py \
  --policy_model_name microsoft/DialoGPT-small \
  --actor_model_type openai \
  --openai_api_key your-api-key \
  --openai_model gpt-3.5-turbo \
  --scenarios_jsonl /abs/path/scenarios.jsonl
```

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