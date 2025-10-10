"""DeepSpeed integration utility functions"""

import json
import os
from typing import Any, Dict, Optional

import deepspeed
import torch
from transformers import PreTrainedModel
import math


def _get_zero_config(
    zero_stage: int,
    offload_optimizer: bool,
    offload_param: bool,
    *,
    reduce_bucket_size: int = 500_000_000,
    allgather_bucket_size: int = 500_000_000,
    overlap_comm: bool = True,
    contiguous_gradients: bool = True,
    reduce_scatter: bool = True,
    allgather_partitions: bool = True,
    round_robin_gradients: bool = True,
    offload_optimizer_pin_memory: bool = True,
    offload_param_pin_memory: bool = True,
) -> Dict[str, Any]:
    """Construct a valid ZeRO config for DeepSpeed (pydantic-safe)."""
    if zero_stage not in (0, 1, 2, 3):
        raise ValueError(f"zero_stage must be 0/1/2/3, got {zero_stage}")

    cfg: Dict[str, Any] = {
        "stage": int(zero_stage),
        "overlap_comm": bool(overlap_comm),
        "contiguous_gradients": bool(contiguous_gradients),
        "reduce_scatter": bool(reduce_scatter),
        "allgather_partitions": bool(allgather_partitions),
        "round_robin_gradients": bool(round_robin_gradients),
        "reduce_bucket_size": int(reduce_bucket_size),
        "allgather_bucket_size": int(allgather_bucket_size),
    }

    # Only include offload keys when enabled; otherwise omit entirely.
    if offload_optimizer:
        cfg["offload_optimizer"] = {
            "device": "cpu",          # "cpu" or "nvme"
            "pin_memory": bool(offload_optimizer_pin_memory),
            # Advanced (可按需开放):
            # "buffer_count": 5,
            # "fast_init": False,
        }
    if offload_param:
        cfg["offload_param"] = {
            "device": "cpu",          # "cpu" or "nvme"
            "pin_memory": bool(offload_param_pin_memory),
            # "nvme_path": "/local_nvme",  # 若使用 nvme
        }
    return cfg


def setup_deepspeed_config(
    train_micro_batch_size_per_gpu: int = 1,
    gradient_accumulation_steps: Optional[int] = 1,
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
    """Create a DeepSpeed configuration (pydantic 校验通过版本)."""

    # ---- Precision guards ----
    if fp16_enabled and bf16_enabled:
        # DeepSpeed 不允许同时启用两种混精
        raise ValueError("fp16_enabled 与 bf16_enabled 不能同时为 True。")

    # ---- World size / GA 计算与对齐 ----
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    if num_gpus < 1:
        num_gpus = 1

    train_batch_size = train_micro_batch_size_per_gpu * gradient_accumulation_steps * num_gpus

    total_steps = int(kwargs.get("total_steps", 10_000))

    # ---- Optimizer ----
    optimizer_cfg = {
        "type": "AdamW",
        "params": {
            "lr": float(learning_rate),
            "eps": float(adam_eps),
            "betas": [float(adam_beta1), float(adam_beta2)],
            "weight_decay": float(weight_decay),
        },
    }

    # ---- Scheduler ----
    scheduler_cfg = {
        "type": "WarmupDecayLR",
        "params": {
            "warmup_min_lr": 0.0,
            "warmup_max_lr": float(learning_rate),
            "warmup_num_steps": int(warmup_steps),
            "total_num_steps": total_steps,
        },
    }

    # ---- Precision ----
    fp16_cfg = {"enabled": bool(fp16_enabled)}
    if fp16_enabled:
        # 仅保留 DeepSpeed 认可的字段；0 表示动态 loss scale
        fp16_cfg.update(
            {
                "loss_scale": 0,
                "initial_scale_power": 16,
                "loss_scale_window": 1000,
                "hysteresis": 2,
                "min_loss_scale": 1,
            }
        )

    bf16_cfg = {"enabled": bool(bf16_enabled)}

    # ---- ZeRO ----
    zero_cfg = _get_zero_config(
        zero_stage=zero_stage,
        offload_optimizer=offload_optimizer,
        offload_param=offload_param,
        reduce_bucket_size=int(kwargs.get("reduce_bucket_size", 500_000_000)),
        allgather_bucket_size=int(kwargs.get("allgather_bucket_size", 500_000_000)),
        overlap_comm=bool(kwargs.get("overlap_comm", True)),
        contiguous_gradients=bool(kwargs.get("contiguous_gradients", True)),
        reduce_scatter=bool(kwargs.get("reduce_scatter", True)),
        allgather_partitions=bool(kwargs.get("allgather_partitions", True)),
        round_robin_gradients=bool(kwargs.get("round_robin_gradients", True)),
        offload_optimizer_pin_memory=bool(
            kwargs.get("offload_optimizer_pin_memory", True)
        ),
        offload_param_pin_memory=bool(kwargs.get("offload_param_pin_memory", True)),
    )

    if zero_stage == 3:
        zero_cfg["stage3_gather_16bit_weights_on_model_save"] = True
        zero_cfg["overlap_comm"] = False
        zero_cfg["contiguous_gradients"] = False
        zero_cfg["reduce_scatter"] = True
        zero_cfg["allgather_partitions"] = True
        zero_cfg["round_robin_gradients"] = True
        zero_cfg["sub_group_size"] = 2e6
        zero_cfg["reduce_bucket_size"] = 2e7
        zero_cfg["allgather_bucket_size"] = 2e7
        zero_cfg["zero_quantized_weights"] = False
        zero_cfg["zero_quantized_gradients"] = False
        zero_cfg["stage3_prefetch_bucket_size"] = 2e7
        zero_cfg["stage3_param_persistence_threshold"] = 0
        zero_cfg["stage3_max_live_parameters"] = 2e7
        zero_cfg["stage3_max_reuse_distance"] = 2e7
        zero_cfg["stage3_gather_16bit_weights_on_model_save"] = True

    # ---- Activation checkpointing ----
    act_ckpt_cfg = {
        "partition_activations": bool(kwargs.get("partition_activations", False)),
        "cpu_checkpointing": bool(kwargs.get("cpu_checkpointing", False)),
        "contiguous_memory_optimization": bool(
            kwargs.get("contiguous_memory_optimization", False)
        ),
        "number_checkpoints": kwargs.get("number_checkpoints", None),
        "synchronize_checkpoint_boundary": bool(
            kwargs.get("synchronize_checkpoint_boundary", False)
        ),
        "profile": bool(kwargs.get("profile_checkpointing", False)),
    }

    # ---- Compose final config ----
    config: Dict[str, Any] = {
        "train_batch_size": int(train_batch_size),
        "train_micro_batch_size_per_gpu": int(train_micro_batch_size_per_gpu),
        "gradient_accumulation_steps": int(gradient_accumulation_steps),
        "optimizer": optimizer_cfg,
        "scheduler": scheduler_cfg,
        "gradient_clipping": float(gradient_clipping),
        "fp16": fp16_cfg,
        "bf16": bf16_cfg,
        "zero_optimization": zero_cfg,
        "activation_checkpointing": act_ckpt_cfg,
        "steps_per_print": int(kwargs.get("steps_per_print", 100)),
        "wall_clock_breakdown": bool(kwargs.get("wall_clock_breakdown", False)),
        "dump_state": bool(kwargs.get("dump_state", False)),
    }

    # ---- 追加自定义键（白名单之外）----
    skip_keys = {
        "total_steps",
        "reduce_bucket_size",
        "allgather_bucket_size",
        "overlap_comm",
        "contiguous_gradients",
        "reduce_scatter",
        "allgather_partitions",
        "round_robin_gradients",
        "offload_optimizer_pin_memory",
        "offload_param_pin_memory",
        "partition_activations",
        "cpu_checkpointing",
        "contiguous_memory_optimization",
        "number_checkpoints",
        "synchronize_checkpoint_boundary",
        "profile_checkpointing",
        "steps_per_print",
        "wall_clock_breakdown",
        "dump_state",
    }
    for k, v in kwargs.items():
        if k not in skip_keys:
            config[k] = v

    # ---- 保存为 JSON ----
    if save_config_path:
        os.makedirs(os.path.dirname(save_config_path) or ".", exist_ok=True)
        with open(save_config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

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
