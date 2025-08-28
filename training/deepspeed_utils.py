"""DeepSpeed integration utility functions"""

import json
import os
from typing import Any, Dict, Optional

import deepspeed
import torch
from transformers import PreTrainedModel


def setup_deepspeed_config(
    train_batch_size: int = 16,
    train_micro_batch_size_per_gpu: int = 1,
    gradient_accumulation_steps: Optional[int] = None,
    learning_rate: float = 1e-5,
    adam_eps: float = 1e-8,
    adam_beta1: float = 0.9,
    adam_beta2: float = 0.999,
    weight_decay: float = 0.01,
    warmup_steps: int = 100,
    fp16_enabled: bool = True,
    bf16_enabled: bool = False,
    zero_stage: int = 2,
    gradient_clipping: float = 1.0,
    offload_optimizer: bool = False,
    offload_param: bool = False,
    save_config_path: Optional[str] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Create DeepSpeed configuration

    Args:
        train_batch_size: 全局批次大小
        train_micro_batch_size_per_gpu: 每GPU微批次大小
        gradient_accumulation_steps: 梯度累积步数 (自动计算如果为None)
        learning_rate: 学习率
        adam_eps: Adam epsilon
        adam_beta1: Adam beta1
        adam_beta2: Adam beta2
        weight_decay: 权重衰减
        warmup_steps: 预热步数
        fp16_enabled: Whether to启用FP16
        bf16_enabled: Whether to启用BF16
        zero_stage: ZeRO优化stage (0, 1, 2, 3)
        gradient_clipping: 梯度裁剪
        offload_optimizer: Whether to卸载优化器到CPU
        offload_param: Whether to卸载参数到CPU
        save_config_path: 配置保存路径
        **kwargs: 其他配置参数

    Returns:
        DeepSpeed configuration字典
    """

    # Automatically calculate gradient accumulation steps
    if gradient_accumulation_steps is None:
        num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
        gradient_accumulation_steps = max(
            1, train_batch_size // (train_micro_batch_size_per_gpu * num_gpus)
        )

    # 基础configuration
    config = {
        "train_batch_size": train_batch_size,
        "train_micro_batch_size_per_gpu": train_micro_batch_size_per_gpu,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        # Optimizerconfiguration
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": learning_rate,
                "eps": adam_eps,
                "betas": [adam_beta1, adam_beta2],
                "weight_decay": weight_decay,
            },
        },
        # Learning rate调度器
        "scheduler": {
            "type": "WarmupDecayLR",
            "params": {
                "warmup_min_lr": 0,
                "warmup_max_lr": learning_rate,
                "warmup_num_steps": warmup_steps,
                "total_num_steps": kwargs.get("total_steps", 10000),
            },
        },
        # Gradient裁剪
        "gradient_clipping": gradient_clipping,
        # 混合精度
        "fp16": (
            {
                "enabled": fp16_enabled,
                "auto_cast": False,
                "loss_scale": 0,
                "initial_scale_power": 16,
                "loss_scale_window": 1000,
                "hysteresis": 2,
                "min_loss_scale": 1,
            }
            if fp16_enabled
            else {"enabled": False}
        ),
        "bf16": {"enabled": bf16_enabled},
        # ZeROOptimizeconfiguration
        "zero_optimization": _get_zero_config(
            zero_stage,
            offload_optimizer,
            offload_param,
            kwargs.get("zero_force_ds_cpu_optimizer", True),
        ),
        # ActivateCheck点
        "activation_checkpointing": {
            "partition_activations": kwargs.get("partition_activations", False),
            "cpu_checkpointing": kwargs.get("cpu_checkpointing", False),
            "contiguous_memory_optimization": kwargs.get(
                "contiguous_memory_optimization", False
            ),
            "number_checkpoints": kwargs.get("number_checkpoints", None),
            "synchronize_checkpoint_boundary": kwargs.get(
                "synchronize_checkpoint_boundary", False
            ),
            "profile": kwargs.get("profile_checkpointing", False),
        },
        # 其他configuration
        "steps_per_print": kwargs.get("steps_per_print", 100),
        "wall_clock_breakdown": kwargs.get("wall_clock_breakdown", False),
        "dump_state": kwargs.get("dump_state", False),
    }

    # 添加其他自定义configuration
    for key, value in kwargs.items():
        if key not in [
            "total_steps",
            "zero_force_ds_cpu_optimizer",
            "partition_activations",
            "cpu_checkpointing",
            "contiguous_memory_optimization",
            "number_checkpoints",
            "synchronize_checkpoint_boundary",
            "profile_checkpointing",
            "steps_per_print",
            "wall_clock_breakdown",
            "dump_state",
        ]:
            config[key] = value

    # Saveconfiguration到file
    if save_config_path:
        os.makedirs(os.path.dirname(save_config_path), exist_ok=True)
        with open(save_config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        print(f"DeepSpeed config saved to: {save_config_path}")

    return config


def _get_zero_config(
    stage: int,
    offload_optimizer: bool = False,
    offload_param: bool = False,
    force_ds_cpu_optimizer: bool = True,
) -> Dict[str, Any]:
    """GetZeROOptimizeconfiguration

    Args:
        stage: ZeRO stage (0, 1, 2, 3)
        offload_optimizer: Whether to卸载优化器
        offload_param: Whether to卸载参数
        force_ds_cpu_optimizer: 强制使用DeepSpeed CPU优化器

    Returns:
        ZeRO配置字典
    """
    if stage == 0:
        return {"stage": 0}

    config = {
        "stage": stage,
        "allgather_partitions": True,
        "allgather_bucket_size": 5e8,
        "overlap_comm": True,
        "reduce_scatter": True,
        "reduce_bucket_size": 5e8,
        "contiguous_gradients": True,
        "round_robin_gradients": True,
    }

    # Stage 2 特定configuration
    if stage >= 2:
        config.update(
            {
                "cpu_offload": offload_optimizer,
                "offload_optimizer": (
                    {
                        "device": "cpu" if offload_optimizer else "none",
                        "nvme_path": None,
                        "buffer_count": 4,
                        "fast_init": False,
                    }
                    if offload_optimizer
                    else False
                ),
            }
        )

        if force_ds_cpu_optimizer and offload_optimizer:
            config["offload_optimizer"]["pin_memory"] = True

    # Stage 3 特定configuration
    if stage == 3:
        config.update(
            {
                "offload_param": (
                    {
                        "device": "cpu" if offload_param else "none",
                        "nvme_path": None,
                        "buffer_count": 5,
                        "buffer_size": 1e8,
                        "max_in_cpu": 1e9,
                        "pin_memory": True if offload_param else False,
                    }
                    if offload_param
                    else False
                ),
                "sub_group_size": 1e9,
                "prefetch_bucket_size": 5e7,
                "param_persistence_threshold": 1e5,
                "model_persistence_threshold": 1e8,
                "max_live_parameters": 1e9,
                "max_reuse_distance": 1e9,
                "gather_16bit_weights_on_model_save": True,
            }
        )

    return config


def initialize_deepspeed(
    model: PreTrainedModel,
    config: Dict[str, Any],
    model_parameters: Optional[Any] = None,
    args: Optional[Any] = None,
) -> Any:
    """InitializeDeepSpeed engine

    Args:
        model: 要训练的模型
        config: DeepSpeed configuration
        model_parameters: 模型参数 (默认使用model.parameters())
        args: 命令行参数

    Returns:
        DeepSpeed engine
    """
    if model_parameters is None:
        model_parameters = model.parameters()

    engine, optimizer, _, _ = deepspeed.initialize(
        args=args, model=model, model_parameters=model_parameters, config=config
    )

    return engine, optimizer


def save_deepspeed_checkpoint(
    engine: Any,
    checkpoint_dir: str,
    tag: str = "latest",
    client_state: Optional[Dict[str, Any]] = None,
) -> str:
    """SaveDeepSpeedCheck点

    Args:
        engine: DeepSpeed engine
        checkpoint_dir: 检查点目录
        tag: 检查点标签
        client_state: 客户端状态字典

    Returns:
        保存的检查点路径
    """
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint_path = engine.save_checkpoint(
        save_dir=checkpoint_dir, tag=tag, client_state=client_state
    )

    print(f"Checkpoint saved to: {checkpoint_path}")
    return checkpoint_path


def load_deepspeed_checkpoint(
    engine: Any, checkpoint_dir: str, tag: str = "latest"
) -> Dict[str, Any]:
    """LoadDeepSpeedCheck点

    Args:
        engine: DeepSpeed engine
        checkpoint_dir: 检查点目录
        tag: 检查点标签

    Returns:
        客户端状态字典
    """
    _, client_state = engine.load_checkpoint(load_dir=checkpoint_dir, tag=tag)

    print(f"Checkpoint loaded from: {checkpoint_dir}/{tag}")
    return client_state


def get_deepspeed_config_template(
    model_size: str = "small", use_offload: bool = False
) -> Dict[str, Any]:
    """Get预定义的DeepSpeedconfiguration模板

    Args:
        model_size: 模型大小 ("small", "medium", "large", "xl")
        use_offload: Whether to使用CPU offload

    Returns:
        配置字典
    """
    templates = {
        "small": {  # < 1B parameters
            "train_batch_size": 32,
            "train_micro_batch_size_per_gpu": 4,
            "learning_rate": 1e-5,
            "zero_stage": 1,
            "fp16_enabled": True,
            "gradient_clipping": 1.0,
        },
        "medium": {  # 1B - 7B parameters
            "train_batch_size": 16,
            "train_micro_batch_size_per_gpu": 2,
            "learning_rate": 5e-6,
            "zero_stage": 2,
            "fp16_enabled": True,
            "gradient_clipping": 1.0,
            "offload_optimizer": use_offload,
        },
        "large": {  # 7B - 30B parameters
            "train_batch_size": 8,
            "train_micro_batch_size_per_gpu": 1,
            "learning_rate": 2e-6,
            "zero_stage": 3,
            "bf16_enabled": True,
            "fp16_enabled": False,
            "gradient_clipping": 1.0,
            "offload_optimizer": True,
            "offload_param": use_offload,
        },
        "xl": {  # > 30B parameters
            "train_batch_size": 4,
            "train_micro_batch_size_per_gpu": 1,
            "learning_rate": 1e-6,
            "zero_stage": 3,
            "bf16_enabled": True,
            "fp16_enabled": False,
            "gradient_clipping": 1.0,
            "offload_optimizer": True,
            "offload_param": True,
        },
    }

    if model_size not in templates:
        raise ValueError(
            f"Unknown model size: {model_size}. Choose from {list(templates.keys())}"
        )

    return templates[model_size]


def estimate_memory_requirements(
    num_parameters: int,
    batch_size: int,
    sequence_length: int,
    zero_stage: int = 2,
    use_fp16: bool = True,
) -> Dict[str, float]:
    """估算内存需求

    Args:
        num_parameters: 模型参数数量
        batch_size: 批次大小
        sequence_length: 序列长度
        zero_stage: ZeRO stage
        use_fp16: Whether to使用FP16

    Returns:
        内存需求字典 (单位: GB)
    """
    param_size = 2 if use_fp16 else 4  # bytes per parameter

    # 基础内存需求
    model_memory = (num_parameters * param_size) / (1024**3)  # GB

    # Activate内存 (粗略估算)
    activation_memory = (batch_size * sequence_length * 1024 * param_size) / (
        1024**3
    )  # GB

    # Optimizer状态内存
    if zero_stage == 0:
        optimizer_memory = model_memory * 2  # Adam: momentum + variance
    elif zero_stage == 1:
        optimizer_memory = model_memory * 2 / torch.cuda.device_count()
    elif zero_stage == 2:
        optimizer_memory = model_memory * 2 / torch.cuda.device_count()
    else:  # stage 3
        optimizer_memory = model_memory * 2 / torch.cuda.device_count()
        model_memory = (
            model_memory / torch.cuda.device_count()
        )  # Parameters also partitioned

    total_memory = model_memory + optimizer_memory + activation_memory

    return {
        "model_memory_gb": model_memory,
        "optimizer_memory_gb": optimizer_memory,
        "activation_memory_gb": activation_memory,
        "total_memory_gb": total_memory,
        "per_gpu_memory_gb": total_memory,
    }
