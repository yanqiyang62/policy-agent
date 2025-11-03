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
import os
from tqdm import tqdm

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
        "--user_temperature", 
        type=float, 
        default=None,
        help="Temperature for user model (default: use --temperature)"
    )

    parser.add_argument(
        "--assistant_temperature", 
        type=float, 
        default=None,
        help="Temperature for assistant model (default: use --temperature)"
    )

    parser.add_argument(
        "--top_p", 
        type=float, 
        default=0.99,
        help="Top-p sampling parameter"
    )

    parser.add_argument(
        "--reasoning_effort", 
        type=str, 
        default='minimal',
        help="Reasoning effort parameter for API calls (default for both assistant and user)"
    )

    parser.add_argument(
        "--assistant_reasoning_effort", 
        type=str, 
        default=None,
        help="Reasoning effort parameter for assistant model (default: use --reasoning_effort)"
    )

    parser.add_argument(
        "--user_reasoning_effort", 
        type=str, 
        default=None,
        help="Reasoning effort parameter for user model (default: use --reasoning_effort)"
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
        "--input_file",
        type=str,
        default="sampled_500.json",
        help="Input JSON file containing system configurations"
    )

    parser.add_argument(
        "--vllm_mode",
        type=str,
        choices=["colocate", "server_subprocess", "server_existing"],
        default="server_existing",
        help="vLLM running mode: colocate (direct Python API), server_subprocess (start server in subprocess), server_existing (use existing server)"
    )

    parser.add_argument(
        "--vllm_server_port",
        type=int,
        default=8000,
        help="Port for vLLM server (used in server modes)"
    )

    parser.add_argument(
        "--use_in_process_vllm", 
        action="store_true",
        help="Deprecated: use --vllm_mode server_subprocess instead"
    )

    parser.add_argument(
        "--judge_reasoning_effort",
        type=str,
        choices=["low", "medium", "high"],
        default="high",
        help="Reasoning effort parameter for judge models (judge_end and judge_ORM)"
    )

    args = parser.parse_args()
    return args

# === 调用封装 ===
def chat(model, model_name, history, temperature, role, is_colocate=False, top_p=0.99, reasoning_effort='minimal'):
    """调用单个模型并返回回复
    
    Args:
        model: OpenAI client (for server mode) or vllm LLM instance (for colocate mode)
        model_name: Model name (for server mode) or ignored (for colocate mode)
        history: Conversation history
        temperature: Sampling temperature
        role: Role (assistant/user)
        is_colocate: Whether using colocate mode (vllm LLM instance)
        top_p: Top-p sampling parameter
        reasoning_effort: Reasoning effort parameter for API calls
    """
    if is_colocate:
        # Colocate mode: use vllm LLM directly
        from vllm import SamplingParams
        messages = history
        # Convert OpenAI format to vllm format if needed
        prompt = model.get_tokenizer().apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=2048,
        )
        outputs = model.generate([prompt], sampling_params=sampling_params)
        return outputs[0].outputs[0].text.strip()
    else:
        # Server mode: use OpenAI client
        response = model.chat.completions.create(
            model=model_name,
            messages=history,
            temperature=temperature,
            top_p=top_p,
            reasoning_effort=reasoning_effort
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
                print(f"vLLM API 可用 (端口 {port})")
                return
        except Exception:
            pass
        time.sleep(1)
    raise TimeoutError(f"等待 vLLM API 超时 (端口 {port})")

def start_vllm(args):
    """启动 vLLM 服务器子进程"""
    port = str(args.vllm_server_port)
    cmd = [
        "python",
        "-m", "vllm.entrypoints.openai.api_server",
        "--model", args.local_model_name_path,
        "--host", "0.0.0.0",
        "--port", port
    ]

    proc = subprocess.Popen(cmd)
    wait_for_vllm_http(args.local_model_name_path, port=args.vllm_server_port)
    return proc

def init_vllm_colocate(args):
    """初始化 colocate 模式的 vLLM LLM 实例"""
    from vllm import LLM
    print(f'初始化 vLLM colocate 模式，模型路径: {args.local_model_name_path}')
    llm = LLM(model=args.local_model_name_path)
    print('vLLM colocate 模式初始化完成')
    return llm

def generate_output_filename(args, user_temp, assistant_temp, user_reasoning_effort, assistant_reasoning_effort):
    """根据参数组合生成输出文件名"""
    # 提取模型名称（简化显示）
    assistant_model = args.assistant_model_name
    if assistant_model == "local":
        # 对于本地模型，使用路径的最后一部分
        assistant_model = os.path.basename(args.local_model_name_path)
    
    user_model = args.user_model_name
    # 简化模型名称（移除特殊字符，限制长度）
    assistant_model = assistant_model.replace("/", "_").replace("-", "_")[:30]
    user_model = user_model.replace("/", "_").replace("-", "_")[:30]
    
    # 构建文件名
    parts = [
        f"assistant_{assistant_model}_T{assistant_temp:.2f}",
        f"user_{user_model}_T{user_temp:.2f}",
        f"top_p{args.top_p:.2f}"
    ]
    
    # 如果 reasoning_effort 不是默认值，也加到文件名中
    if assistant_reasoning_effort != 'minimal' or user_reasoning_effort != 'minimal':
        if assistant_reasoning_effort == user_reasoning_effort:
            # 如果两者相同，只添加一个
            parts.append(f"reasoning_{assistant_reasoning_effort}")
        else:
            # 如果不同，分别添加
            if assistant_reasoning_effort != 'minimal':
                parts.append(f"assistant_reasoning_{assistant_reasoning_effort}")
            if user_reasoning_effort != 'minimal':
                parts.append(f"user_reasoning_{user_reasoning_effort}")
    
    # 如果 judge_reasoning_effort 不是默认值，也加到文件名中
    if args.judge_reasoning_effort != 'high':
        parts.append(f"judge_reasoning_{args.judge_reasoning_effort}")
    
    filename = "_".join(parts) + ".jsonl"
    return filename

# === 主流程 ===
def run_dialogue(args):
    system_configs = read_json_config(args.input_file)
    
    # 处理向后兼容：如果使用了 --use_in_process_vllm，则自动设置为 server_subprocess 模式
    if args.use_in_process_vllm and args.vllm_mode == "server_existing":
        args.vllm_mode = "server_subprocess"
        print("检测到 --use_in_process_vllm，自动设置 vllm_mode 为 server_subprocess")

    # 初始化 vLLM（根据模式）
    assistant_vllm_llm = None  # colocate 模式的 LLM 实例
    vllm_server_proc = None  # server_subprocess 模式的进程
    
    if args.assistant_model_name == "local":
        if args.vllm_mode == "colocate":
            # Colocate 模式：直接初始化 vLLM LLM 实例
            assistant_vllm_llm = init_vllm_colocate(args)
        elif args.vllm_mode == "server_subprocess":
            # Server 子进程模式：启动 vLLM 服务器
            print('启动 vLLM 服务器子进程...')
            vllm_server_proc = start_vllm(args)

    # 设置 temperature 默认值
    user_temp = args.user_temperature if args.user_temperature is not None else args.temperature
    assistant_temp = args.assistant_temperature if args.assistant_temperature is not None else args.temperature
    
    # 设置 reasoning_effort 默认值
    user_reasoning_effort = args.user_reasoning_effort if args.user_reasoning_effort is not None else args.reasoning_effort
    assistant_reasoning_effort = args.assistant_reasoning_effort if args.assistant_reasoning_effort is not None else args.reasoning_effort
    
    # 生成输出文件名
    fname = generate_output_filename(args, user_temp, assistant_temp, user_reasoning_effort, assistant_reasoning_effort)
    print(f"输出文件: {fname}")

    for i, sc in enumerate(tqdm(system_configs, desc="处理对话")):
        #if sc["id"] != "f710a17e-e272-47d1-a323-e3151956a6e3_21":
        #    continue
        user_system_message, assistant_system_message = to_dual_persona_system_messages(sc)
        
        # 初始化 assistant client（根据模式）
        if args.assistant_model_name == "local":
            if args.vllm_mode == "colocate":
                # Colocate 模式：不需要 client，使用 assistant_vllm_llm
                assistant_client = None
            else:
                # Server 模式：使用 OpenAI client 连接 vLLM 服务器
                assistant_client = OpenAI( 
                    base_url=f"http://localhost:{args.vllm_server_port}/v1",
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
                # Assistant 回复
                if args.assistant_model_name == "local":
                    if args.vllm_mode == "colocate":
                        # Colocate 模式：直接使用 vLLM LLM 实例
                        reply = chat(
                            assistant_vllm_llm, 
                            None, 
                            assistant_history, 
                            assistant_temp, 
                            current_speaker,
                            is_colocate=True,
                            top_p=args.top_p
                        )
                    else:
                        # Server 模式：使用 OpenAI client
                        assistant_model = args.local_model_name_path
                        reply = chat(
                            assistant_client, 
                            assistant_model, 
                            assistant_history, 
                            assistant_temp, 
                            current_speaker,
                            top_p=args.top_p,
                            reasoning_effort=assistant_reasoning_effort
                        )
                else:
                    assistant_model = args.assistant_model_name
                    reply = chat(
                        assistant_client, 
                        assistant_model, 
                        assistant_history, 
                        assistant_temp, 
                        current_speaker,
                        top_p=args.top_p,
                        reasoning_effort=assistant_reasoning_effort
                    )
                
                assistant_history.append({"role": "assistant" , "content": reply})
                user_history.append({"role": "user" , "content": reply})
                records.append({"role": "assistant" , "content": reply})
                current_speaker = "user"
                if judge_end(records, args.judge_model_name, args.temperature, args.third_API_end_point, args.third_API_key, args.auto_thinking, args.judge_reasoning_effort):
                    break

            else:
                # User 回复
                reply = chat(
                    user_client, 
                    args.user_model_name, 
                    user_history, 
                    user_temp, 
                    current_speaker,
                    top_p=args.top_p,
                    reasoning_effort=user_reasoning_effort
                )
                
                user_history.append({"role": "assistant" , "content": reply})
                assistant_history.append({"role": "user" , "content": reply})
                records.append({"role": "user" , "content": reply})
                current_speaker = "assistant"

        score, think = judge_ORM(records, args.judge_model_name, args.temperature, args.third_API_end_point, args.third_API_key, "成功向客户销售产品.", args.auto_thinking, args.judge_reasoning_effort)
        
        trail = sc
        trail["messages"] = records
        trail["ORM"] = score
        trail["ORM_think"] = think
        # === 保存结果 ===
        with open(fname, "a", encoding="utf-8") as f:
            json.dump(trail, f, ensure_ascii=False)
            f.write("\n")  # JSONL 格式：每行一个 JSON 对象
        

if __name__ == "__main__":
    
    args = parse_args()
    
    os.environ["CUDA_VISIBLE_DEVICES"]=args.cuda_visible
    run_dialogue(args)