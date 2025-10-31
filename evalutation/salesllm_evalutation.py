import argparse
from openai import OpenAI
import json
from datetime import datetime
from judge import *
from vllm.entrypoints.openai.api_server import run_server, make_arg_parser
import threading
import subprocess
import time
import requests

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GRPO training script")

    # Model arguments
    parser.add_argument(
        "--assistant_model_name", 
        type=str, 
        required=True
    )

    parser.add_argument(
        "--user_model_name", 
        type=str, 
        required=True
    )

    parser.add_argument(
        "--judge_model_name", 
        type=str, 
        required=True 
    )

    parser.add_argument(    
        "--third_API_end_point",
        type=str,
        default="https://ark.cn-beijing.volces.com/api/v3"
    )
    parser.add_argument(
        "--third_API_key",
        type=str,
        default="9e76d9d0-a5d6-4642-82c0-1033e4f7c1a8"
    )
    parser.add_argument(
        "--local_model_name_path", 
        type=str, 
        default="/data2/models/Qwen3-0.6B-nothink",
    )

    parser.add_argument(
        "--temperature", 
        type=float, 
        default=0.8 
    )

    parser.add_argument(
        "--cuda_visible",
        type=str,
        default="0"
    )
    
    parser.add_argument(
        "--round_num", 
        type=int, 
        default=10
    )

    parser.add_argument(
        "--auto_thinking", 
        action="store_true"
    )

    parser.add_argument(
        "--use_in_process_vllm", 
        action="store_true"
    )

    args = parser.parse_args()
    return args

# === 调用封装 ===
def chat(model, model_name, history, temperature, role):
    if role == 'assistant':
        rea_ef = 'high'
    else:
        rea_ef = None
    """调用单个模型并返回回复"""
    response = model.chat.completions.create(
        model=model_name,
        messages=history,
        temperature=temperature,
        top_p=0.99,
        reasoning_effort=rea_ef
    )
    return response.choices[0].message.content.strip()

def read_json_config(input_path):
    with open(input_path, 'r', encoding='utf-8') as f:
        system_configs = json.load(f)
    return system_configs        

def to_dual_persona_system_messages(config) -> dict[str, list[dict[str, str]]]:
    
    user_system_message = config["user_system_prompt"]
    assistant_system_message = config["assistant_system_prompt"]
    # Return both as lists for consistency
    return  user_system_message, assistant_system_message

def wait_for_vllm_http(model_name, port=8000, timeout=1200):
    url = f"http://127.0.0.1:{port}/v1/completions"
    start = time.time()
    while time.time() - start < timeout:
        try:
            payload = {
                "model": model_name,
                "prompt": "Hello",
                "max_tokens": 1,
            }
            r = requests.post(url, json=payload, timeout=5)
            if r.status_code == 200:
                print("vLLM API 可用")
                return
        except Exception:
            pass
        time.sleep(1)
    raise TimeoutError("等待 vLLM API 超时")

def start_vllm(args):
    #os.environ["VLLM_DEVICE"] = "cpu"  # 强制 CPU 启动
    #os.environ["VLLM_LOGGING_LEVEL"] = "DEBUG"
    cmd = [
    "python",
    "-m", "vllm.entrypoints.openai.api_server",
    "--model", args.local_model_name_path,
    "--host", "0.0.0.0",
    "--port", "8000"
    ]

    proc = subprocess.Popen(cmd)

                            #stdout=subprocess.PIPE,
                            #stderr=subprocess.STDOUT,
                            #text=True)

    wait_for_vllm_http(args.local_model_name_path)

# === 主流程 ===
def run_dialogue(args):
    system_configs = read_json_config('sampled_500.json')
    
    fname = "api_test_500_records.json"

    if args.assistant_model_name == "local" and args.use_in_process_vllm:
        print('startinging vllm...')
        start_vllm(args)

    for i, sc in enumerate(system_configs):
        #if sc["id"] != "e8dcdedd-60d2-4d5f-831d-0c69f57ca4f3_26":
        #    continue
        user_system_message, assistant_system_message = to_dual_persona_system_messages(sc)
        
        if args.assistant_model_name == "local":
            assistant_client = OpenAI( 
                base_url="http://localhost:8000/v1",
                api_key="local-key"
                )
        else:
            assistant_client = OpenAI( 
                base_url=args.third_API_end_point,
                api_key=args.third_API_key
                )
        
        user_client = OpenAI( 
            base_url=args.third_API_end_point,
            api_key=args.third_API_key
            )

        assistant_history = [
            {"role": "system", "content": assistant_system_message + " 请说中文。"}
        ]

        user_history = [
            {"role": "system", "content": user_system_message + " 请说中文。"}
        ]

        records = []
        
        current_speaker = "user"
        for turn in range(args.round_num):
            if current_speaker == "assistant":
                if args.assistant_model_name == "local":
                    assistant_model = args.local_model_name_path
                else:
                    assistant_model = args.assistant_model_name
                
                reply = chat(assistant_client, assistant_model, assistant_history, args.temperature, current_speaker)
                
                assistant_history.append({"role": "assistant" , "content": reply})

                user_history.append({"role": "user" , "content": reply})

                records.append({"role": "assistant" , "content": reply})
                current_speaker = "user"
                if judge_end(records, args.judge_model_name, args.temperature, args.third_API_end_point, args.third_API_key, args.auto_thinking):
                    break

            else:
                reply = chat(user_client, args.user_model_name, user_history, args.temperature, current_speaker)
                
                user_history.append({"role": "assistant" , "content": reply})

                assistant_history.append({"role": "user" , "content": reply})

                records.append({"role": "user" , "content": reply})
                current_speaker = "assistant"    
            print(records)

        score = judge_ORM(records, args.judge_model_name, args.temperature, args.third_API_end_point, args.third_API_key, "成功向客户销售产品.", args.auto_thinking)
        print("此对话ORM:", score)
        
        
        trail = sc
        trail["messages"] = records
        trail["ORM"] = score
        # === 保存结果 ===
        with open(fname, "a", encoding="utf-8") as f:
            json.dump(trail, f, ensure_ascii=False, indent=2)
        print(f"第{i+1}个对话已保存到 {fname}")
        

if __name__ == "__main__":
    
    args = parse_args()
    
    os.environ["CUDA_VISIBLE_DEVICES"]=args.cuda_visible
    run_dialogue(args)