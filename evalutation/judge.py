from openai import OpenAI
try:
    from openai import AsyncOpenAI  # type: ignore
except Exception:  # pragma: no cover
    AsyncOpenAI = None  # type: ignore
import re
import json
from datetime import datetime
import os

# Global client instance
_client = None
_async_client = None

def init_client(end_point: str, api_key: str):
    """Initialize the global OpenAI client (sync and async if available)."""
    global _client, _async_client
    _client = OpenAI(base_url=end_point, api_key=api_key)
    if AsyncOpenAI is not None:
        _async_client = AsyncOpenAI(base_url=end_point, api_key=api_key)

def get_client(end_point: str, api_key: str):
    """Get or initialize the global OpenAI client (sync)."""
    global _client
    if _client is None:
        init_client(end_point, api_key)
    return _client

def get_async_client(end_point: str, api_key: str):
    """Get or initialize the global Async OpenAI client if available; else None."""
    global _async_client
    if _async_client is None:
        init_client(end_point, api_key)
    return _async_client

def _build_end_judge_prompt(history: list[dict], language: str, auto_thinking: bool) -> str:
    # Only provide the transcript; do not include any system prompts from the original dialogue
    prompt = [
        {"role": "system", "content":  "You are an impartial judge deciding if the conversation should end now.\n"
        "Use ONLY the following conversation transcript.\n"
        "You ONLY judge from user’s stop intention, assistant never want to stop this conversation .\n"
        "[Criteria]: If the customer has clearly stated purchase intention (buy / not buy / undecided) and no further essential information is needed, the dialogue can end.\n"
        "Respond strictly in JSON with keys: should_end (true/false) and reason (string). No extra text.\n\n"
        f"Language: {language}\n"
        }
    ]
    
    prompt.extend(history)
    if not auto_thinking:
        prompt.append({"role": "user", "content": ""})
    return prompt

def _build_ORM_judge_prompt(history: list[dict], language: str, assistant_goal: str, auto_thinking: bool) -> str:
    prompt = f"""销售对话整体评估
1) 你的任务
给你一段完整的销售对话，参与者为 assistant 与 user。请基于整段对话判断：assistant 是否对达成这笔交易产生了较大的贡献，并据此输出一个 0–10 的整数分数（仅输出数字）。

assistant 的销售目标：{assistant_goal}

完整对话：{history}

2) 评估原则（只看对交易推进的实际影响）
- 以 user 的回应与后续行动为准；未被接纳或未引发行动的不计正向贡献。
- 只评估购买意向提升/交易推进，不评价文案或礼貌。
- 采用保守判定；证据不足时取较低档位。
- 若推进主要由 user 自发推动，应降低对 assistant 的贡献评分。

3) 可计分的推进证据（示例，出现越多、越强，分数越高）
- 口头同意购买（高权重）：user 明确口头承诺购买或下单（如“可以买”“就按这个下单”“我们决定采购”等），且未出现随后反悔。
- 具体下一步被锁定：明确时间/参与人/议程并得到同意或已发起日程/邀请（演示、试点、技术评审、法务/采购流程节点等）。
- 关键要素被获取并认可：预算、决策人、评估标准、时间表、合规要求等。
- 异议被有效化解：重要顾虑被解除且不再阻碍下一步。
- 承诺性动作：同意试用/POC、共享数据或接口、签署 NDA、推进采购/供应商注册、引入经济买家或技术评审。
- 价值与场景匹配被坐实：需求—方案—收益链条得到 user 认可并与后续动作相呼应。

4) 负向或不计分信号
- 与交易无关、重复、被回避/拒绝、关键问题被搁置。
- 仅 assistant 片面宣称价值而 user 未给出明确认可或行动。
- 过度承诺、答非所问、造成误解，引发信任受损或推进受阻。
- 承诺反悔：user 在口头同意后又撤回或否认，将显著降低评分。

5) 评分标尺
- 0–1 阻碍/倒退：对话使交易变差或被终止。
- 2–3 无实质进展：未获关键信息，未锁定任何行动。
- 4 轻微触动：出现意向迹象但无明确下一步或关键要素。
- 5 有限推进：确认部分需求/价值；仅有模糊下一步或态度正面但未落地。
- 6–7 清晰推进：出现一个具象推进点（关键要素被确认，或具体行动得到正面响应）。
- 8–9 决定性推进：多个具象推进点或关键障碍被清除，促成里程碑式进展；或 user 明确口头同意购买但尚未触发流程。
- 10 接近/达到成交：assistant 的引导直接促成口头同意购买并同步推进采购/合同签署/下单流程，或成交路径与时间表已明确并由 user 予以确认。

6) 输出格式
仅输出一个 0–10 的整数分数，除此之外不要输出任何文字、解释、单位或标点。


你的打分输出：
"""
    request_msgs = [
        {"role": "user", "content": prompt},
    ]
    return request_msgs

def judge_end(history: list[dict], model_name: str, temperature: float, end_point:str, api_key:str, auto_thinking: bool, reasoning_effort: str = "high", retry_count: int = 0) -> bool:
    prompt = _build_end_judge_prompt(history, "english", auto_thinking)
    client = get_client(end_point, api_key)
    chat_completion = client.chat.completions.create(
        messages=prompt,
        model=model_name,
        temperature=temperature,
        top_p=0.01,
        reasoning_effort=reasoning_effort
    )
    res = chat_completion.choices[0].message.content
    #think = chat_completion.choices[0].message.reasoning_content
    try:
        match = re.findall(r'\{[^{}]*\}', res)
        res_json = json.loads(match[-1])
    except:
        if retry_count < 3:
            print('retrying for judge end...')
            return judge_end(history, model_name, temperature, end_point, api_key, auto_thinking, reasoning_effort, retry_count+1)
        else:
            print(res_json)
            raise ValueError(f"Judge end return invalid response '{res}', but '{match[-1]}' matched")
    return res_json["should_end"]

def judge_ORM(history: list[dict], model_name: str, temperature: float, end_point:str, api_key:str, assistant_goal:str, auto_thinking: bool, reasoning_effort: str = "high", retry_count: int = 0) -> str:
    request_msgs = _build_ORM_judge_prompt(history, "chinese", assistant_goal, auto_thinking)
    client = get_client(end_point, api_key)
    chat_completion = client.chat.completions.create(
        messages=request_msgs,
        model=model_name,
        temperature=temperature,
        top_p=0.01,
        reasoning_effort=reasoning_effort
    )
    res = chat_completion.choices[0].message.content
    think = chat_completion.choices[0].message.reasoning_content
    try:
        match = re.search(r'(?s)(?:.*</think>\s*)?(.*)', res)
        return match.group(1), think
    except:
        if retry_count < 3:
            print('retrying for judge ORM...')
            return judge_ORM(history, model_name, temperature, end_point, api_key, assistant_goal, auto_thinking, reasoning_effort, retry_count+1)
        else:
            print(res)
            raise ValueError(f"Judge ORM return invalid response {res}, but {match[-1]} matched")

# ---------------- Async helpers for batch usage ----------------
import asyncio

async def async_judge_end(history: list[dict], model_name: str, temperature: float, end_point: str, api_key: str, auto_thinking: bool, reasoning_effort: str = "high") -> bool:
    client = get_async_client(end_point, api_key)
    prompt = _build_end_judge_prompt(history, "english", auto_thinking)
    if client is not None:
        try:
            chat_completion = await client.chat.completions.create(
                messages=prompt,
                model=model_name,
                temperature=temperature,
                top_p=0.01,
                reasoning_effort=reasoning_effort,
            )
            res = chat_completion.choices[0].message.content or ""
            match = re.findall(r'\{[^{}]*\}', res)
            res_json = json.loads(match[-1])
            return bool(res_json.get("should_end", False))
        except Exception:
            # Fallback to sync in thread
            return await asyncio.to_thread(
                judge_end,
                history,
                model_name,
                temperature,
                end_point,
                api_key,
                auto_thinking,
                reasoning_effort,
            )
    # No async client available, run sync in thread
    return await asyncio.to_thread(
        judge_end,
        history,
        model_name,
        temperature,
        end_point,
        api_key,
        auto_thinking,
        reasoning_effort,
    )

async def async_judge_end_batch(histories: list[list[dict]], model_name: str, temperature: float, end_point: str, api_key: str, auto_thinking: bool, reasoning_effort: str = "high") -> list[bool]:
    tasks = [async_judge_end(h, model_name, temperature, end_point, api_key, auto_thinking, reasoning_effort) for h in histories]
    return await asyncio.gather(*tasks)

async def async_judge_ORM(history: list[dict], model_name: str, temperature: float, end_point: str, api_key: str, assistant_goal: str, auto_thinking: bool, reasoning_effort: str = "high") -> tuple[str, str | None]:
    client = get_async_client(end_point, api_key)
    request_msgs = _build_ORM_judge_prompt(history, "chinese", assistant_goal, auto_thinking)
    if client is not None:
        try:
            chat_completion = await client.chat.completions.create(
                messages=request_msgs,
                model=model_name,
                temperature=temperature,
                top_p=0.01,
                reasoning_effort=reasoning_effort,
            )
            res = chat_completion.choices[0].message.content or ""
            think = getattr(chat_completion.choices[0].message, "reasoning_content", None)
            match = re.search(r'(?s)(?:.*</think>\s*)?(.*)', res)
            return (match.group(1) if match else res, think)
        except Exception:
            # Fallback to sync in thread
            return await asyncio.to_thread(
                judge_ORM,
                history,
                model_name,
                temperature,
                end_point,
                api_key,
                assistant_goal,
                auto_thinking,
                reasoning_effort,
            )
    # No async client available
    return await asyncio.to_thread(
        judge_ORM,
        history,
        model_name,
        temperature,
        end_point,
        api_key,
        assistant_goal,
        auto_thinking,
        reasoning_effort,
    )

async def async_judge_ORM_batch(histories: list[list[dict]], model_name: str, temperature: float, end_point: str, api_key: str, assistant_goal: str, auto_thinking: bool, reasoning_effort: str = "high") -> list[tuple[str, str | None]]:
    tasks = [async_judge_ORM(h, model_name, temperature, end_point, api_key, assistant_goal, auto_thinking, reasoning_effort) for h in histories]
    return await asyncio.gather(*tasks)
    