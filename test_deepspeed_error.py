#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script to reproduce the DeepSpeed engine_timers error
"""

import os
os.environ["WORLD_SIZE"] = "1"
os.environ["RANK"] = "0"
os.environ["LOCAL_RANK"] = "0"
os.environ["MASTER_ADDR"] = "localhost"
os.environ["MASTER_PORT"] = "29503"

import torch
import deepspeed
from transformers import AutoModelForCausalLM, AutoTokenizer

def test_deepspeed_engine():
    """Test DeepSpeed engine creation and attributes"""

    print("Testing DeepSpeed engine creation...")

    # Load a small model for testing
    model_name = "/opt/nlp/MODELS/Qwen/Qwen2.5-3B-Instruct"

    try:
        # Load model and tokenizer
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            trust_remote_code=True
        )
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

        print("Model loaded: {}".format(model.__class__.__name__))

        # Create DeepSpeed config similar to your setup
        ds_config = {
            "train_batch_size": 2,
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": 1,
            "optimizer": {
                "type": "AdamW",
                "params": {
                    "lr": 5e-6,
                    "eps": 1e-8,
                    "betas": [0.9, 0.999],
                    "weight_decay": 0.01,
                },
            },
            "scheduler": {
                "type": "WarmupDecayLR",
                "params": {
                    "warmup_min_lr": 0.0,
                    "warmup_max_lr": 5e-6,
                    "warmup_num_steps": 10,
                    "total_num_steps": 10000,
                },
            },
            "gradient_clipping": 1.0,
            "fp16": {"enabled": False},
            "bf16": {"enabled": False},
            "zero_optimization": {
                "stage": 0,
                "overlap_comm": True,
                "contiguous_gradients": True,
                "reduce_scatter": True,
                "allgather_partitions": True,
                "round_robin_gradients": True,
                "reduce_bucket_size": 500000000,
                "allgather_bucket_size": 500000000,
            },
            "activation_checkpointing": {
                "partition_activations": False,
                "cpu_checkpointing": False,
                "contiguous_memory_optimization": False,
                "number_checkpoints": None,
                "synchronize_checkpoint_boundary": False,
                "profile": False,
            },
            "steps_per_print": 100,
            "wall_clock_breakdown": False,
            "dump_state": False,
        }

        print("Creating DeepSpeed engine...")
        try:
            engine, optimizer, _, _ = deepspeed.initialize(
                model=model,
                model_parameters=[p for p in model.parameters() if p.requires_grad],
                config=ds_config
            )
        except Exception as init_error:
            print("DeepSpeed initialization failed: {}".format(init_error))
            print("Trying alternative approach...")
            # Try to create a simple engine without distributed features
            try:
                # Create a basic DeepSpeed config without distributed features
                simple_config = {
                    "optimizer": {
                        "type": "AdamW",
                        "params": {
                            "lr": 5e-6,
                            "eps": 1e-8,
                            "betas": [0.9, 0.999],
                            "weight_decay": 0.01,
                        },
                    },
                    "fp16": {"enabled": False},
                    "bf16": {"enabled": False},
                }

                # Initialize with a mock args object to avoid MPI
                class MockArgs:
                    def __init__(self):
                        self.local_rank = 0
                        self.world_size = 1

                mock_args = MockArgs()
                engine, optimizer, _, _ = deepspeed.initialize(
                    args=mock_args,
                    model=model,
                    model_parameters=[p for p in model.parameters() if p.requires_grad],
                    config=simple_config
                )
                print("Successfully created engine with simplified config")
            except Exception as alt_error:
                print("Alternative initialization also failed: {}".format(alt_error))
                return None

        print("DeepSpeed engine created: {}".format(type(engine)))

        # Check available attributes
        print("\nChecking engine attributes:")
        attrs = [attr for attr in dir(engine) if not attr.startswith('_')]
        print("Available attributes: {}...".format(attrs[:20]))  # Show first 20

        # Check if engine_timers exists
        if hasattr(engine, 'engine_timers'):
            print("[OK] engine_timers attribute exists")
            print("engine_timers type: {}".format(type(engine.engine_timers)))
        else:
            print("[ERROR] engine_timers attribute NOT found")

        # Try to access engine_timers to see the exact error
        try:
            timers = engine.engine_timers
            print("Successfully accessed engine_timers: {}".format(timers))
        except AttributeError as e:
            print("AttributeError when accessing engine_timers: {}".format(e))

        # Check other timer-related attributes
        timer_attrs = [attr for attr in attrs if 'timer' in attr.lower()]
        print("Timer-related attributes: {}".format(timer_attrs))

        return engine

    except Exception as e:
        print("Error during test: {}".format(e))
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    test_deepspeed_engine()
