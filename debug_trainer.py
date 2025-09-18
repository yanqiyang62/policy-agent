#!/usr/bin/env python3
"""
Debug wrapper for train_grpo.py
This script allows you to debug the GRPO training process in VS Code by directly calling the main function
with predefined arguments instead of using command line arguments.
"""
import sys
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "7"
from unittest.mock import patch
# Import the main training function
from train_grpo import main

def setup_environment_for_deepspeed():
    """设置 DeepSpeed 调试环境变量"""
    # DeepSpeed 环境变量
    os.environ["WORLD_SIZE"] = "1"
    os.environ["RANK"] = "0"
    os.environ["LOCAL_RANK"] = "0"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29503"

    print("🚀 DeepSpeed 环境设置:")
    print(f"   📊 GPU: {os.environ.get('CUDA_VISIBLE_DEVICES', 'auto')}")
    print(f"   🌐 World Size: {os.environ['WORLD_SIZE']}")
    print(f"   🏠 Master: {os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}")
    print("=" * 60)


def create_debug_args():
    """Create debug arguments for GRPO training"""
    setup_environment_for_deepspeed()
    
    # You can modify these arguments based on your debugging needs
    debug_args = [
        # Script name (required for argparse)
        "debug_train_grpo.py",
        
        # Required arguments
        "--policy_model_name", "/opt/nlp/MODELS/Qwen/Qwen2.5-3B-Instruct",  # Small model for quick debugging
        "--scenarios_jsonl", "data_demo/scenarios.jsonl",   # Using existing scenarios file
        
        # Training arguments - smaller values for faster debugging
        "--num_epochs", "1",
        "--batch_size", "2",
        "--learning_rate", "5e-6",
        "--max_length", "256",
        "--warmup_steps", "10",
        
        # Rollout arguments
        "--num_turns", "2",
        "--responses_per_turn", "2",
        "--beam_width", "2",
        "--max_depth", "4",
        
        # Output directory
        "--output_dir", "./debug_outputs",
        
        # Logging
        "--logging_steps", "1",
        "--save_steps", "50",
        "--eval_steps", "50",
        
        # Device
        "--device", "cuda",
        # "--reward_udf", "scripts.rewards:ruler_based_reward",
        # "--reward_model_fn", "scripts.rewards:model_based_reward",
        "--use_deepspeed",
        "--zero_stage", "0",
        "--gradient_checkpointing"
        # Disable advanced features for debugging
        # "--use_deepspeed",  # Commented out for simpler debugging
        # "--use_wandb",      # Commented out for simpler debugging
    ]
    
    return debug_args




def main_debug():
    """Main debug function"""
    
    print("=== GRPO Training Debug Mode ===")
    print("This script allows you to debug train_grpo.py in VS Code")
    print("Set breakpoints in this file or in train_grpo.py to debug the training process")
    print()
    
    # Create debug arguments
    debug_args = create_debug_args()
    
    print(f"Using scenarios file: data_demo/scenarios.jsonl")
    
    print("Debug arguments:")
    for i in range(1, len(debug_args), 2):  # Skip script name, print pairs
        if i + 1 < len(debug_args):
            print(f"  {debug_args[i]}: {debug_args[i+1]}")
        else:
            print(f"  {debug_args[i]}")
    print()
    
    # Patch sys.argv to use our debug arguments
    with patch.object(sys, 'argv', debug_args):
        try:
            print("Starting GRPO training...")
            print("=" * 50)
            
            # Call the main function from train_grpo.py
            # You can set breakpoints here or in train_grpo.py
            main()
            
            print("=" * 50)
            print("Training completed successfully!")
            
        except KeyboardInterrupt:
            print("\nTraining interrupted by user")
        except Exception as e:
            print(f"\nError during training: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    # You can set a breakpoint here to start debugging
    main_debug()
