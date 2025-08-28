#!/usr/bin/env python3
"""
Complete GRPO training script
Integrates rollout, GRPO loss, DeepSpeed and different types of models
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


from models import OnlineModel, InferenceModel, OpenAIModel
from rollouts import BeamSearchRollout, TreeSearchRollout, DialogueNode, ScenarioConfigLoader
from rollouts.base import MaxDepthTermination, RuleBasedTermination
from training import GRPOTrainer, setup_deepspeed_config
from losses import GrpoLoss


def parse_args():
    """解析命令行Args"""
    parser = argparse.ArgumentParser(description="GRPO训练脚本")
    
    # modelArgs
    parser.add_argument("--policy_model_name", type=str, required=True,
                       help="策略模型名称或路径")
    parser.add_argument("--reference_model_name", type=str, default=None,
                       help="参考模型名称或路径")
    parser.add_argument("--actor_model_type", type=str, default="same_as_policy",
                       choices=["same_as_policy", "inference", "openai"],
                       help="Actor模型类型")
    parser.add_argument("--actor_model_name", type=str, default=None,
                       help="Actor模型名称（如果与policy不同）")
    
    # OpenAIArgs
    parser.add_argument("--openai_api_key", type=str, default=None,
                       help="OpenAI API密钥")
    parser.add_argument("--openai_model", type=str, default="gpt-3.5-turbo",
                       help="OpenAI模型名称")
    parser.add_argument("--openai_base_url", type=str, default=None,
                       help="OpenAI API基础URL")
    
    # TrainingArgs
    parser.add_argument("--num_epochs", type=int, default=3,
                       help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=4,
                       help="批次大小")
    parser.add_argument("--learning_rate", type=float, default=1e-5,
                       help="学习率")
    parser.add_argument("--max_length", type=int, default=512,
                       help="最大序列长度")
    parser.add_argument("--warmup_steps", type=int, default=100,
                       help="预热步数")
    parser.add_argument("--kl_coef", type=float, default=0.1,
                       help="KL散度系数")
    parser.add_argument("--clip_coef", type=float, default=0.2,
                       help="PPO裁剪系数")
    
    # RolloutArgs
    parser.add_argument("--rollout_type", type=str, default="beam_search",
                       choices=["beam_search", "tree_search"],
                       help="Rollout类型")
    parser.add_argument("--num_turns", type=int, default=3,
                       help="每次rollout的对话轮数")
    parser.add_argument("--responses_per_turn", type=int, default=2,
                       help="每轮生成的响应数")
    parser.add_argument("--beam_width", type=int, default=3,
                       help="Beam search宽度")
    parser.add_argument("--max_depth", type=int, default=6,
                       help="最大对话深度")
    
    # DeepSpeedArgs
    parser.add_argument("--use_deepspeed", action="store_true",
                       help="是否使用DeepSpeed")
    parser.add_argument("--deepspeed_config", type=str, default=None,
                       help="DeepSpeed配置文件路径")
    parser.add_argument("--zero_stage", type=int, default=2,
                       choices=[0, 1, 2, 3], help="ZeRO优化stage")
    parser.add_argument("--fp16", action="store_true",
                       help="是否使用FP16")
    parser.add_argument("--bf16", action="store_true",
                       help="是否使用BF16")
    parser.add_argument("--gradient_checkpointing", action="store_true",
                       help="是否使用梯度检查点")
    parser.add_argument("--offload_optimizer", action="store_true",
                       help="是否卸载优化器到CPU")
    parser.add_argument("--offload_param", action="store_true",
                       help="是否卸载参数到CPU")
    
    # outputArgs
    parser.add_argument("--output_dir", type=str, default="./outputs",
                       help="输出目录")
    parser.add_argument("--save_steps", type=int, default=500,
                       help="保存间隔")
    parser.add_argument("--logging_steps", type=int, default=10,
                       help="日志间隔")
    parser.add_argument("--eval_steps", type=int, default=500,
                       help="评估间隔")
    
    # 奖励函数
    parser.add_argument("--reward_udf", type=str, default=None,
                       help="Python path to user-defined reward function: module:function")
    parser.add_argument("--reward_model_fn", type=str, default=None,
                       help="Python path to reward model function: module:function")
def _import_callable(path: Optional[str]):
    if not path:
        return None
    if ":" not in path:
        raise ValueError("Callable path must be in 'module:function' format")
    module_name, func_name = path.split(":", 1)
    import importlib
    mod = importlib.import_module(module_name)
    fn = getattr(mod, func_name, None)
    if fn is None or not callable(fn):
        raise ValueError(f"Function '{func_name}' not found or not callable in module '{module_name}'")
    return fn
    
    # 场景配置（JSONL）
    parser.add_argument("--scenarios_jsonl", type=str, required=True,
                       help="Path to JSONL with system prompt, persona, and trigger utterances")
    parser.add_argument("--scenario_filter", type=str, default=None,
                       help="只加载指定的scenario_id（可选）")
    
    # 其他
    parser.add_argument("--use_wandb", action="store_true",
                       help="是否使用Weights & Biases")
    parser.add_argument("--wandb_project", type=str, default="grpo-training",
                       help="W&B项目名称")
    parser.add_argument("--seed", type=int, default=42,
                       help="随机种子")
    parser.add_argument("--device", type=str, default="auto",
                       help="设备 (auto, cuda, cpu)")
    
    return parser.parse_args()


def setup_device(device: str) -> torch.device:
    """Set设备"""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        return torch.device(device)


def load_policy_model(
    model_name: str,
    device: torch.device,
    use_fp16: bool = False,
    use_bf16: bool = False
) -> tuple:
    """Load策略model"""
    print(f"加载策略模型: {model_name}")
    
    # Loadtokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True
    )
    
    # Setpad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Loadmodel
    model_kwargs = {
        "trust_remote_code": True,
        "device_map": "auto" if device.type == "cuda" else None,
    }
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    
    # CreateOnlineModel
    online_model = OnlineModel(
        name="policy_model",
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_new_tokens=512
    )
    
    return online_model, tokenizer


def create_actor_model(
    actor_type: str,
    policy_model: OnlineModel,
    actor_model_name: Optional[str] = None,
    device: torch.device = None,
    openai_api_key: Optional[str] = None,
    openai_model: str = "gpt-3.5-turbo",
    openai_base_url: Optional[str] = None,
    **kwargs
):
    """CreateActormodel"""
    
    if actor_type == "same_as_policy":
        return policy_model
    
    elif actor_type == "inference":
        if not actor_model_name:
            raise ValueError("使用inference模型时必须指定actor_model_name")
        
        print(f"创建推理Actor模型: {actor_model_name}")
        actor_model = InferenceModel(
            name="actor_inference",
            model=actor_model_name,
            device=device,
            use_pipeline=True,
            **kwargs
        )
        return actor_model
    
    elif actor_type == "openai":
        print(f"创建OpenAI Actor模型: {openai_model}")
        actor_model = OpenAIModel(
            name="actor_openai",
            model_name=openai_model,
            api_key=openai_api_key,
            base_url=openai_base_url,
            max_tokens=512,
            **kwargs
        )
        return actor_model
    
    else:
        raise ValueError(f"不支持的actor模型类型: {actor_type}")


def create_rollout(
    rollout_type: str,
    policy_model,
    actor_model,
    beam_width: int,
    max_depth: int,
    **kwargs
):
    """CreateRollout实例"""
    
    # Create终止条件
    max_depth_condition = MaxDepthTermination(max_depth=max_depth)
    
    # 自定义终止条件：Check对话Complete
    def conversation_complete(node: DialogueNode) -> bool:
        message = node.message.lower()
        return any(phrase in message for phrase in [
            "goodbye", "bye", "see you", "that's all", "thank you for your help",
            "no more questions", "i'm satisfied", "that answers my question"
        ])
    
    completion_condition = RuleBasedTermination(
        conversation_complete, 
        reason="natural_completion"
    )
    
    termination_conditions = [max_depth_condition, completion_condition]
    
    if rollout_type == "beam_search":
        rollout = BeamSearchRollout(
            policy_model=policy_model,
            actor_model=actor_model,
            termination_conditions=termination_conditions,
            beam_width=beam_width,
            generation_config={"temperature": 1.0, "top_p": 0.9}
        )
    
    elif rollout_type == "tree_search":
        from rollouts.tree_search import SearchStrategy
        rollout = TreeSearchRollout(
            policy_model=policy_model,
            actor_model=actor_model,
            termination_conditions=termination_conditions,
            search_strategy=SearchStrategy.BEST_FIRST,
            max_width=beam_width,
            max_nodes=50
        )
    
    else:
        raise ValueError(f"不支持的rollout类型: {rollout_type}")
    
    return rollout


def create_training_data(args) -> List[DialogueNode]:
    """Create training data strictly from JSONL scenarios (no fallbacks)."""
    loader = ScenarioConfigLoader(args.scenarios_jsonl)
    scenarios = loader.all()
    if args.scenario_filter:
        scenarios = [s for s in scenarios if s.scenario_id == args.scenario_filter]
    if not scenarios:
        raise ValueError("No scenarios loaded. Ensure scenarios_jsonl exists and optional scenario_filter matches.")
    
    root_nodes: List[DialogueNode] = []
    for sc in scenarios:
        if not sc.trigger_utterances:
            raise ValueError(f"Scenario '{sc.scenario_id}' must provide at least one trigger_utterances entry.")
        start_user = sc.trigger_utterances[0]
        root = DialogueNode(message=start_user, role="user", metadata={
            "scenario_id": sc.scenario_id,
            "scenario_metadata": sc.metadata,
            "system_messages": sc.to_system_messages(),
        })
        root_nodes.append(root)
    return root_nodes


def main():
    """主函数"""
    args = parse_args()
    
    # Set随机种子
    torch.manual_seed(args.seed)
    
    # Set设备
    device = setup_device(args.device)
    print(f"使用设备: {device}")
    
    # Createoutputdirectory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # SaveArgs
    with open(os.path.join(args.output_dir, "training_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    
    # Load策略model
    policy_model, tokenizer = load_policy_model(
        args.policy_model_name,
        device,
        args.fp16,
        args.bf16
    )
    
    # Create参考model（如果指定）
    reference_model = None
    if args.reference_model_name:
        print(f"加载参考模型: {args.reference_model_name}")
        reference_model, _ = load_policy_model(
            args.reference_model_name,
            device,
            args.fp16,
            args.bf16
        )
        reference_model.eval()  # 参考model始终为Evaluation模式
    
    # CreateActormodel
    actor_model = create_actor_model(
        args.actor_model_type,
        policy_model,
        args.actor_model_name,
        device,
        args.openai_api_key,
        args.openai_model,
        args.openai_base_url
    )
    
    # CreateRollout
    rollout = create_rollout(
        args.rollout_type,
        policy_model,
        actor_model,
        args.beam_width,
        args.max_depth
    )
    
    # DeepSpeedconfiguration
    deepspeed_config = None
    if args.use_deepspeed:
        if args.deepspeed_config and os.path.exists(args.deepspeed_config):
            with open(args.deepspeed_config, 'r') as f:
                deepspeed_config = json.load(f)
        else:
            deepspeed_config = setup_deepspeed_config(
                train_batch_size=args.batch_size,
                train_micro_batch_size_per_gpu=1,
                learning_rate=args.learning_rate,
                warmup_steps=args.warmup_steps,
                fp16_enabled=args.fp16,
                bf16_enabled=args.bf16,
                zero_stage=args.zero_stage,
                offload_optimizer=args.offload_optimizer,
                offload_param=args.offload_param,
                save_config_path=os.path.join(args.output_dir, "deepspeed_config.json")
            )
    
    # Import UDF and reward model functions if provided
    reward_udf = _import_callable(args.reward_udf)
    reward_model_fn = _import_callable(args.reward_model_fn)
    
    # CreateTraining器
    trainer = GRPOTrainer(
        policy_model=policy_model,
        rollout=rollout,
        reward_function=reward_udf,
        tokenizer=tokenizer,
        reference_model=reference_model,
        reward_model_fn=reward_model_fn,
        deepspeed_config=deepspeed_config,
        output_dir=args.output_dir,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        max_length=args.max_length,
        gradient_checkpointing=args.gradient_checkpointing,
        use_wandb=args.use_wandb
    )
    
    # CreateTrainingdata
    print("创建训练数据...")
    train_root_nodes = create_training_data(args)
    
    # 划分一部分作为Evaluationdata
    split_idx = int(len(train_root_nodes) * 0.8)
    eval_root_nodes = train_root_nodes[split_idx:]
    train_root_nodes = train_root_nodes[:split_idx]
    
    print(f"训练样本数: {len(train_root_nodes)}")
    print(f"评估样本数: {len(eval_root_nodes)}")
    
    # StartTraining
    print("\n开始GRPO训练...")
    training_results = trainer.train(
        train_root_nodes=train_root_nodes,
        num_epochs=args.num_epochs,
        num_turns=args.num_turns,
        responses_per_turn=args.responses_per_turn,
        batch_size=args.batch_size,
        eval_root_nodes=eval_root_nodes,
        kl_coef=args.kl_coef,
        clip_coef=args.clip_coef
    )
    
    # SaveTrainingresult
    results_path = os.path.join(args.output_dir, "training_results.json")
    with open(results_path, 'w') as f:
        # 将tensor转换为可序列化的格式
        serializable_results = {}
        for k, v in training_results.items():
            if isinstance(v, torch.Tensor):
                serializable_results[k] = v.item()
            else:
                serializable_results[k] = v
        json.dump(serializable_results, f, indent=2)
    
    print(f"\n训练完成!")
    print(f"最佳奖励: {training_results['best_reward']:.4f}")
    print(f"总训练时间: {training_results['total_time']:.2f}秒")
    print(f"结果保存至: {args.output_dir}")
    
    # TestGenerate
    print("\n=== 测试生成 ===")
    test_node = DialogueNode(
        message="请解释什么是transformer架构？",
        role="user"
    )
    
    policy_model.eval()
    test_response, _ = policy_model.generate_response(
        conversation_history=[{"role": "user", "content": test_node.message}],
        temperature=0.7,
        max_length=256
    )
    
    print(f"用户: {test_node.message}")
    print(f"助手: {test_response}")


if __name__ == "__main__":
    main()
