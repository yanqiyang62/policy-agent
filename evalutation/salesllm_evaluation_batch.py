import argparse
import asyncio
from openai import OpenAI
try:
    from openai import AsyncOpenAI  # type: ignore
except Exception:  # pragma: no cover
    AsyncOpenAI = None  # type: ignore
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

    # Optional overrides to distinguish end vs ORM judging
    parser.add_argument(
        "--judge_end_reasoning_effort",
        type=str,
        choices=["low", "medium", "high"],
        default=None,
        help="Override reasoning_effort specifically for stop-judge (judge_end). Defaults to --judge_reasoning_effort"
    )
    parser.add_argument(
        "--judge_orm_reasoning_effort",
        type=str,
        choices=["low", "medium", "high"],
        default=None,
        help="Override reasoning_effort specifically for ORM judge (judge_ORM). Defaults to --judge_reasoning_effort"
    )

    parser.add_argument(
        "--round_batch_size",
        type=int,
        default=20,
        help="Batch size per generation round"
    )

    parser.add_argument(
        "--flush_every",
        type=int,
        default=50,
        help="Flush to disk every N writes"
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
    
    # judge 努力度标注：优先显示分开的 end/orm 参数；否则回退到旧参数
    judge_end_effort = args.judge_end_reasoning_effort if args.judge_end_reasoning_effort else args.judge_reasoning_effort
    judge_orm_effort = args.judge_orm_reasoning_effort if args.judge_orm_reasoning_effort else args.judge_reasoning_effort
    if args.judge_end_reasoning_effort or args.judge_orm_reasoning_effort:
        if judge_end_effort != 'high':
            parts.append(f"judge_end_{judge_end_effort}")
        if judge_orm_effort != 'high':
            parts.append(f"judge_orm_{judge_orm_effort}")
    else:
        if args.judge_reasoning_effort != 'high':
            parts.append(f"judge_reasoning_{args.judge_reasoning_effort}")
    
    filename = "_".join(parts) + ".jsonl"
    return filename

# === 结果汇总 ===
def summarize_scores(output_file_path: str) -> None:
    """读取输出 JSONL，按 difficulty 统计平均分与数量，并输出整体平均分。

    若某条数据缺少 difficulty 或 ORM 非数字，将跳过该条。
    """
    from collections import defaultdict

    difficulty_to_scores = defaultdict(list)
    total_scores = []
    total_items = 0
    skipped_items = 0

    try:
        with open(output_file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                total_items += 1
                try:
                    obj = json.loads(line)
                except Exception:
                    skipped_items += 1
                    continue

                difficulty = obj.get("difficulty")
                raw_score = obj.get("ORM")

                # 解析分数为 float
                try:
                    if isinstance(raw_score, (int, float)):
                        score = float(raw_score)
                    elif isinstance(raw_score, str):
                        score = float(raw_score.strip())
                    else:
                        raise ValueError("ORM is not numeric")
                except Exception:
                    skipped_items += 1
                    continue

                if not difficulty:
                    skipped_items += 1
                    continue

                difficulty_to_scores[difficulty].append(score)
                total_scores.append(score)

        print("===============================================")
        print(f"Summary for {output_file_path}")
        for name in sorted(difficulty_to_scores.keys()):
            scores = difficulty_to_scores[name]
            avg = sum(scores) / len(scores) if scores else 0.0
            print(f"{name} average score: {avg}")
            print(f"{name} number of data: {len(scores)}")
            print("===============================================")

        if total_scores:
            whole_avg = sum(total_scores) / len(total_scores)
            print(f"whole average score: {whole_avg}")
        else:
            print("whole average score: N/A (no valid items)")

        if skipped_items:
            print(f"[info] skipped {skipped_items} invalid items out of {total_items} total lines")
    except FileNotFoundError:
        print(f"[warn] summary skipped: file not found {output_file_path}")

# === 主流程 ===
async def _async_generate_openai(async_client, sync_client, model_name, messages, temperature, top_p=0.99, reasoning_effort='minimal', max_tokens=None):
    if async_client is not None:
        resp = await async_client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()
    # fallback to sync client in thread
    def _call():
        r = sync_client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
        )
        return (r.choices[0].message.content or "").strip()
    return await asyncio.to_thread(_call)


async def async_run_dialogue(args):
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

    # 初始化 clients（重用连接）
    # assistant
    assistant_async_client = None
    assistant_sync_client = None
    assistant_model_name = None
    if args.assistant_model_name == "local":
        if args.vllm_mode == "colocate":
            assistant_async_client = None
            assistant_sync_client = None
            assistant_model_name = None
        else:
            assistant_model_name = args.local_model_name_path
            base_url = f"http://localhost:{args.vllm_server_port}/v1"
            if AsyncOpenAI is not None:
                assistant_async_client = AsyncOpenAI(base_url=base_url, api_key="local-key")
            assistant_sync_client = OpenAI(base_url=base_url, api_key="local-key")
    else:
        assistant_model_name = args.assistant_model_name
        if AsyncOpenAI is not None:
            assistant_async_client = AsyncOpenAI(base_url=args.third_API_end_point, api_key=args.third_API_key)
        assistant_sync_client = OpenAI(base_url=args.third_API_end_point, api_key=args.third_API_key)

    # user
    if AsyncOpenAI is not None:
        user_async_client = AsyncOpenAI(base_url=args.third_API_end_point, api_key=args.third_API_key)
    else:
        user_async_client = None
    user_sync_client = OpenAI(base_url=args.third_API_end_point, api_key=args.third_API_key)

    # 准备 sessions
    sessions = []
    for sc in system_configs:
        user_system_message, assistant_system_message = to_dual_persona_system_messages(sc)
        sessions.append({
            "config": sc,
            "assistant_history": [{"role": "system", "content": assistant_system_message + " 请说中文。"}],
            "user_history": [{"role": "system", "content": user_system_message + " 请说中文。"}],
            "records": [],
            "current_speaker": "user",
            "turns": 0,
            "done": False,
        })

    total = len(sessions)
    written = 0

    pbar = tqdm(total=total, desc="处理对话", unit="conv")

    turn_index = 0
    judge_end_effort = args.judge_end_reasoning_effort if args.judge_end_reasoning_effort is not None else args.judge_reasoning_effort
    judge_orm_effort = args.judge_orm_reasoning_effort if args.judge_orm_reasoning_effort is not None else args.judge_reasoning_effort
    while True:
        pending = [s for s in sessions if (not s["done"]) and (s["turns"] < args.round_num)]
        if not pending:
            break
        is_user_turn = (turn_index % 2 == 0)

        # 选出本轮需要生成的会话（按角色）
        current_role = "user" if is_user_turn else "assistant"
        candidates = [s for s in pending if s["current_speaker"] == current_role]
        if not candidates:
            turn_index += 1
            continue

        # 分批
        for i in range(0, len(candidates), args.round_batch_size):
            chunk = candidates[i:i + args.round_batch_size]

            if is_user_turn:
                async def _gen_user(sess):
                    messages = sess["user_history"]
                    try:
                        reply = await _async_generate_openai(
                            user_async_client,
                            user_sync_client,
                            args.user_model_name,
                            messages,
                            user_temp,
                            top_p=args.top_p,
                            reasoning_effort=user_reasoning_effort,
                        )
                    except Exception as exc:
                        reply = f"[error generating user message: {str(exc)}]"
                    sess["user_history"].append({"role": "assistant", "content": reply})
                    sess["assistant_history"].append({"role": "user", "content": reply})
                    sess["records"].append({"role": "user", "content": reply})
                    sess["current_speaker"] = "assistant"
                    sess["turns"] += 1
                    return sess

                await asyncio.gather(*[_gen_user(s) for s in chunk])
            else:
                async def _gen_asst(sess):
                    try:
                        if args.assistant_model_name == "local" and args.vllm_mode == "colocate":
                            # 同步 vLLM LLM 放到线程池
                            def _call_colocate():
                                return chat(assistant_vllm_llm, None, sess["assistant_history"], assistant_temp, "assistant", is_colocate=True, top_p=args.top_p)
                            reply = await asyncio.to_thread(_call_colocate)
                        else:
                            reply = await _async_generate_openai(
                                assistant_async_client,
                                assistant_sync_client,
                                assistant_model_name,
                                sess["assistant_history"],
                                assistant_temp,
                                top_p=args.top_p,
                                reasoning_effort=assistant_reasoning_effort,
                            )
                    except Exception as exc:
                        reply = f"[error generating assistant message: {str(exc)}]"
                    sess["assistant_history"].append({"role": "assistant", "content": reply})
                    sess["user_history"].append({"role": "user", "content": reply})
                    sess["records"].append({"role": "assistant", "content": reply})
                    sess["current_speaker"] = "user"
                    sess["turns"] += 1
                    return sess

                await asyncio.gather(*[_gen_asst(s) for s in chunk])

                # assistant 回合后批量 judge_end
                from judge import async_judge_end_batch, async_judge_ORM_batch
                to_judge = [s for s in chunk if not s["done"]]
                if to_judge:
                    histories = [s["records"] for s in to_judge]
                    try:
                        ends = await async_judge_end_batch(
                            histories,
                            args.judge_model_name,
                            args.temperature,
                            args.third_API_end_point,
                            args.third_API_key,
                            args.auto_thinking,
                            judge_end_effort,
                        )
                    except Exception as exc:
                        print(f"[warn] async_judge_end_batch failed; falling back to per-session sync for {len(to_judge)} items. Error: {exc}")
                        # 回退：逐个同步
                        ends = []
                        for s in to_judge:
                            try:
                                e = await asyncio.to_thread(
                                    judge_end,
                                    s["records"],
                                    args.judge_model_name,
                                    args.temperature,
                                    args.third_API_end_point,
                                    args.third_API_key,
                                    args.auto_thinking,
                                    judge_end_effort,
                                )
                            except Exception:
                                e = False
                            ends.append(e)
                    just_done = []
                    for s, e in zip(to_judge, ends):
                        if e:
                            s["done"] = True
                            just_done.append(s)

                    # 对刚结束的会话批量 ORM 并写盘
                    if just_done:
                        try:
                            orm_results = await async_judge_ORM_batch(
                                [s["records"] for s in just_done],
                                args.judge_model_name,
                                args.temperature,
                                args.third_API_end_point,
                                args.third_API_key,
                                "成功向客户销售产品.",
                                args.auto_thinking,
                                judge_orm_effort,
                            )
                        except Exception as exc:
                            print(f"[warn] async_judge_ORM_batch failed; falling back to per-session sync for {len(just_done)} items. Error: {exc}")
                            orm_results = []
                            for s in just_done:
                                try:
                                    sc, th = await asyncio.to_thread(
                                        judge_ORM,
                                        s["records"],
                                        args.judge_model_name,
                                        args.temperature,
                                        args.third_API_end_point,
                                        args.third_API_key,
                                        "成功向客户销售产品.",
                                        args.auto_thinking,
                                        judge_orm_effort,
                                    )
                                except Exception as exc:
                                    sc, th = ("0", f"[judge_ORM error: {str(exc)}]")
                                orm_results.append((sc, th))

                        with open(fname, "a", encoding="utf-8") as f:
                            for s, (score, think) in zip(just_done, orm_results):
                                trail = s["config"]
                                trail["messages"] = s["records"]
                                trail["ORM"] = score
                                trail["ORM_think"] = think
                                json.dump(trail, f, ensure_ascii=False)
                                f.write("\n")
                                written += 1
                                if written % max(1, args.flush_every) == 0:
                                    try:
                                        f.flush()
                                    except Exception:
                                        pass
                        pbar.update(len(just_done))

        turn_index += 1

    # 对未通过 judge_end 但达到轮数上限的会话做最终 ORM 并写盘
    remaining = [s for s in sessions if not s["done"]]
    if remaining:
        try:
            from judge import async_judge_ORM_batch
            orm_results = await async_judge_ORM_batch(
                [s["records"] for s in remaining],
                args.judge_model_name,
                args.temperature,
                args.third_API_end_point,
                args.third_API_key,
                "成功向客户销售产品.",
                args.auto_thinking,
                judge_orm_effort,
            )
        except Exception as exc:
            print(f"[warn] async_judge_ORM_batch (final) failed; falling back to per-session sync for {len(remaining)} items. Error: {exc}")
            orm_results = []
            for s in remaining:
                try:
                    sc, th = await asyncio.to_thread(
                        judge_ORM,
                        s["records"],
                        args.judge_model_name,
                        args.temperature,
                        args.third_API_end_point,
                        args.third_API_key,
                        "成功向客户销售产品.",
                        args.auto_thinking,
                        judge_orm_effort,
                    )
                except Exception as exc:
                    sc, th = ("0", f"[judge_ORM error: {str(exc)}]")
                orm_results.append((sc, th))

        with open(fname, "a", encoding="utf-8") as f:
            for s, (score, think) in zip(remaining, orm_results):
                trail = s["config"]
                trail["messages"] = s["records"]
                trail["ORM"] = score
                trail["ORM_think"] = think
                json.dump(trail, f, ensure_ascii=False)
                f.write("\n")
                written += 1
                if written % max(1, args.flush_every) == 0:
                    try:
                        f.flush()
                    except Exception:
                        pass
        pbar.update(len(remaining))

    pbar.close()
    # 输出难度打分与整体平均分
    summarize_scores(fname)
        

if __name__ == "__main__":
    
    args = parse_args()
    
    os.environ["CUDA_VISIBLE_DEVICES"]=args.cuda_visible
    asyncio.run(async_run_dialogue(args))


