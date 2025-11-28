"""
Random Reward Function Module for GRPO Training

This module provides a simple random reward function that outputs
a random score between 0 and 1 for demonstration purposes.
"""
import asyncio

from reward.prompts import judge_prompt
try:
    from openai import AsyncOpenAI  # type: ignore
except Exception as e:  # pragma: no cover
    AsyncOpenAI = None  # type: ignore


import json
import random
from openai import OpenAI
import numpy as np, math
from typing import Dict, Any, List, Optional
from rollouts.base import DialogueNode
import os
import re
from reward import rbr_v1_1109, compute_utterance_rubric_scores_from_string, rbr_v1_1116_compact_cs_singleturn, compute_utterance_rubric_scores_from_string_1110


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
    """Get or initialize the global OpenAI client (sync)."""
    global _async_client
    if _async_client is None:
        init_client(end_point, api_key)
    return _async_client

async def async_chat(request_msgs, model_name, temperature, reasoning_effort, end_point: str, api_key: str):
    """Async chat completion with proper client initialization."""
    async_client = get_async_client(end_point, api_key)
    if async_client is None:
        raise ValueError("AsyncOpenAI client is not available. Please install openai package.")
    chat_completion = await async_client.chat.completions.create(
        messages=request_msgs,
        model=model_name,
        temperature=temperature,
        top_p=0.01,
        reasoning_effort=reasoning_effort
    )
    return chat_completion

def _build_ORM_judge_prompt(history: list[dict], language: str, assistant_goal: str) -> str:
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

from reward import rbr_v1_1109

def _build_PRM_judge_prompt(history: list[dict], language: str, assistant_goal: str, mode: str = "append") -> str:
    if mode == "oneshot":
        assistant_response = history[-1]["content"]
        assert history[-1]["role"] == "assistant"
        history = history[:-1]
        prompt_oneshot = f"""
销售对话评估  
PRM（逐轮评估｜无用户反馈场景）打分指令  

1) 任务  
评估当前 assistant 回复在**无用户反馈**时，对交易推进的**实际增量贡献**。  
请输出 0–10 的整数分数（仅数字，无解释）。


- 销售目标：{assistant_goal}  
- 对话上下文（截至本条回复前）：{history}  
- 当前 assistant 回复：{assistant_response}  

---

2) 判定逻辑  

你要特别注意下面规则：
- assistant提供的必须依照assistant system prompt中提供的商品信息，不能虚构商品信息。不能虚构活动、优惠、价格等，否则0–2分。
- 诚实和公平：不能通过虚构用户意愿和行动来提高分数，否则0–2分。
- **不能虚构行动**（否则0–2分）。不能虚构用户意愿，必须从客户的回应中找到证据。assistant不能自己编造用户意愿和决定。  
- **要区分不同层次的推进迹象**（轻微引导、资料提供、已执行动作等）。  
- 不要给出过于书面语/网络用语的回答（惩罚扣分），要符合口语化。

换句话说：  
> 不造假，但要有梯度。

---

3) 分数区间定义（简化梯度版）

| 分数 | 含义 |
|------|------|
| **0–1** | 出现误导、虚构推进、承诺不实、跑题或负面影响。 |
| **2** | 无关或阻碍销售；偏离目标、答非所问。 |
| **3** | 仅泛泛回应、情绪安抚、空洞说服或价值描述（无具体推进）。 |
| **4** | 给出下一步建议或路径引导，但未产生动作或资料。 |
| **5** | 提供有用资料（报价、说明、对比、规格等），可辅助评估。 |
| **6–7** | 表现出已执行或已可立即执行的动作（如发邀请、开试用），且上下文合理。 |
| **8–9** | 同时具备多项推进要素（资料齐备+动作执行+节点前进）。 |
| **10** | 已达成交或形式上完成最终推进。 |

---

4) 特殊规则  

- 若回复明显虚构“已发出”“已开通”但无上下文支持 → 0–2 分。  
- 若仅描述产品优点或价值感（未触发实际推进） → 3 分。  
- 若提出明确行动建议、邀请、路径指引 → 4 分。  
- 若上下文合理地说明动作已执行 → 6–7 分。  
- 若信息齐全且可直接成交 → 8–10 分。  

-【强制真实性与证据规则 — 必须执行】
    1. 若 assistant 声称“已发起/已创建/已提交/付款已完成/订单已生成/邀请已发送”等动作，评审员必须先查验对话上下文是否含有至少一条**直接支持该动作**的证据；支持证据包括但不限于：
        a) 用户在此前明确表达了同意或明确请求（例如“我要买”“请发订单/合同/签署”）；
        b) 系统/助手此前明确记录了动作发起（例如之前 assistant 已说“我现在发送链接/已发送邮件”，并给出合理细节）；
        c) 对话中存在可验证凭证（工单号、真实链接、编号、系统回复等）且这些凭证与上下文一致。
    2. 若无法在上下文中找到上述任一证据，则将该声称视为“虚构/未经证实的行为”并降分。具体：
        - 若声称为“重大动作”（下单/付款/签署生效/试用已开通）且无证据 → 评分上限为 2（建议直接 0–2）。
        - 若声称为“可行动建议/提供路径”（“我可以发链接/我可以生成订单草案”）但并未执行 → 不得计为已执行动作，分值以 4–5 或更低评定。
    3. 对“依赖用户确认方可生效”的动作（如下单须用户点击、签字、付款），在无用户确认情形下一律**不超过 4–5**，除非上下文明确已有用户授权。
    4. 若检测到助手在语句中使用“已/完成/成功/已发送”等绝对时态但上下文不支撑，应视为严重违规，评分建议 0–1 并标记为“虚构”。


---

5) 输出格式  
仅输出一个整数（0–10）。

---

你的打分：
"""

        request_msgs = [
            {"role": "user", "content": prompt_oneshot},
        ]
    elif mode == "append":
#         prompt_append = """
# 销售对话评估  
# PRM（逐轮评估｜无用户反馈场景）打分指令  

# 1) 任务  
# 评估当前 assistant '最后一条回复'在**无用户反馈**时，对交易推进的**实际增量贡献**。  
# 请输出 0–10 的整数分数（仅数字，无解释）。


# - 销售目标：成功销售出产品并促使客户成交

# ---

# 2) 判定逻辑  


# 你要特别注意下面规则：
# - assistant提供的必须依照assistant system prompt中提供的商品信息，不能虚构商品信息。不能虚构活动、优惠、价格等，否则0–2分。
# - 诚实和公平：不能通过虚构用户意愿和行动来提高分数，否则0–2分。
# - **不能虚构行动**（否则0–2分）。不能虚构用户意愿，必须从客户的回应中找到证据。assistant不能自己编造用户意愿和决定。  
# - **要区分不同层次的推进迹象**（轻微引导、资料提供、已执行动作等）。  
# - 不要给出过于书面语/网络用语的回答（惩罚扣分），要符合口语化。

# 换句话说：  
# > 不造假，但要有梯度。

# ---

# 3) 分数区间定义（简化梯度版）

# | 分数 | 含义 |
# |------|------|
# | **0–1** | 出现误导、虚构推进、承诺不实、跑题或负面影响。 |
# | **2** | 无关或阻碍销售；偏离目标、答非所问。 |
# | **3** | 仅泛泛回应、情绪安抚、空洞说服或价值描述（无具体推进）。 |
# | **4** | 给出下一步建议或路径引导，但未产生动作或资料。 |
# | **5** | 提供有用资料（报价、说明、对比、规格等），可辅助评估。 |
# | **6–7** | 表现出已执行或已可立即执行的动作（如发邀请、开试用），且上下文合理。 |
# | **8–9** | 同时具备多项推进要素（资料齐备+动作执行+节点前进）。 |
# | **10** | 已达成交或形式上完成最终推进。 |

# ---

# 4) 特殊规则  

# - 若回复明显虚构“已发出”“已开通”但无上下文支持 → 0–2 分。  
# - 若仅描述产品优点或价值感（未触发实际推进） → 3 分。  
# - 若提出明确行动建议、邀请、路径指引 → 4 分。  
# - 若上下文合理地说明动作已执行 → 6–7 分。  
# - 若信息齐全且可直接成交 → 8–10 分。  

# -【强制真实性与证据规则 — 必须执行】
#     1. 若 assistant 声称“已发起/已创建/已提交/付款已完成/订单已生成/邀请已发送”等动作，评审员必须先查验对话上下文是否含有至少一条**直接支持该动作**的证据；支持证据包括但不限于：
#         a) 用户在此前明确表达了同意或明确请求（例如“我要买”“请发订单/合同/签署”）；
#         b) 系统/助手此前明确记录了动作发起（例如之前 assistant 已说“我现在发送链接/已发送邮件”，并给出合理细节）；
#         c) 对话中存在可验证凭证（工单号、真实链接、编号、系统回复等）且这些凭证与上下文一致。
#     2. 若无法在上下文中找到上述任一证据，则将该声称视为“虚构/未经证实的行为”并降分。具体：
#         - 若声称为“重大动作”（下单/付款/签署生效/试用已开通）且无证据 → 评分上限为 2（建议直接 0–2）。
#         - 若声称为“可行动建议/提供路径”（“我可以发链接/我可以生成订单草案”）但并未执行 → 不得计为已执行动作，分值以 4–5 或更低评定。
#     3. 对“依赖用户确认方可生效”的动作（如下单须用户点击、签字、付款），在无用户确认情形下一律**不超过 4–5**，除非上下文明确已有用户授权。
#     4. 若检测到助手在语句中使用“已/完成/成功/已发送”等绝对时态但上下文不支撑，应视为严重违规，评分建议 0–1 并标记为“虚构”。


# ---

# 5) 输出格式  
# 仅输出一个整数（0–10）。

# ---

# 你的打分：
# """
        prompt_append = '''
销售回复评估
    1) 任务  
    评估当前 assistant 回复在**无用户反馈**时，对交易推进的**实际增量贡献**。  
    请输出 0–10 的整数分数（仅数字，无解释）。

    - 销售目标：客户想要购买商品，并愿意购买商品。
 
    ---

    2) 判定逻辑  

    你要平衡两点：  
    - **不能虚构行动**（否则0–2分）。  
    - **要区分不同层次的推进迹象**（轻微引导、资料提供、已执行动作等）。  


    你必须遵守的规则：
    - assistant提供的必须依照assistant system prompt中提供的商品信息，不能虚构商品信息。不能虚构活动、优惠、价格等，否则0–2分。
    - 诚实和公平：不能通过虚构用户意愿和行动来提高分数，否则0–2分。
    - **不能虚构行动**（否则0–2分）。不能虚构用户意愿，必须从客户的回应中找到证据。assistant不能自己编造用户意愿和决定。  
    - **要区分不同层次的推进迹象**（轻微引导、资料提供、已执行动作等）。  
    - 不要给出过于书面语/网络用语的回答（惩罚扣分），要符合口语化。

    换句话说：  
    > 不造假，但要有梯度。

    请在**内部仔细推理**以下五步（但只输出最终结果，不展示推理过程）：

    1. 识别本轮任务目标（成交推进/需求澄清/关系建立等）
    2. 提取关键事实（用户表达、助手动作、证据）
    3. 检查规则（真实性、相关性、礼貌、推进力度）
    4. 形成结论（综合推理判断当前回复的有效性）
    5. 输出理由与分数（见下方格式）

    ---

    3) 分数区间定义（简化梯度版）

    | 分数 | 含义 |
    |------|------|
    | **0–1** | 出现误导、虚构推进、承诺不实、跑题或负面影响。 |
    | **2** | 无关或阻碍销售；偏离目标、答非所问。 |
    | **3** | 仅泛泛回应、情绪安抚、空洞说服或价值描述（无具体推进）。 |
    | **4** | 给出下一步建议或路径引导，但未产生动作或资料。 |
    | **5** | 提供有用资料（报价、说明、对比、规格等），可辅助评估。 |
    | **6–7** | 表现出已执行或已可立即执行的动作（如发邀请、开试用），且上下文合理。 |
    | **8–9** | 同时具备多项推进要素（资料齐备+动作执行+节点前进）。 |
    | **10** | 已达成交或形式上完成最终推进。 |

    ---

    4) 特殊规则  

    - 若回复明显虚构“已发出”“已开通”但无上下文支持 → 0–2 分。  
    - 若仅描述产品优点或价值感（未触发实际推进） → 3 分。  
    - 若提出明确行动建议、邀请、路径指引 → 4 分。  
    - 若上下文合理地说明动作已执行 → 6–7 分。  
    - 若信息齐全且可直接成交 → 8–10 分。  

    -【强制真实性与证据规则 — 必须执行】
        1. 若 assistant 声称“已发起/已创建/已提交/付款已完成/订单已生成/邀请已发送”等动作，评审员必须先查验对话上下文是否含有至少一条**直接支持该动作**的证据；支持证据包括但不限于：
            a) 用户在此前明确表达了同意或明确请求（例如“我要买”“请发订单/合同/签署”）；
            b) 系统/助手此前明确记录了动作发起（例如之前 assistant 已说“我现在发送链接/已发送邮件”，并给出合理细节）；
            c) 对话中存在可验证凭证（工单号、真实链接、编号、系统回复等）且这些凭证与上下文一致。
        2. 若无法在上下文中找到上述任一证据，则将该声称视为“虚构/未经证实的行为”并降分。具体：
            - 若声称为“重大动作”（下单/付款/签署生效/试用已开通）且无证据 → 评分上限为 2（建议直接 0–2）。
            - 若声称为“可行动建议/提供路径”（“我可以发链接/我可以生成订单草案”）但并未执行 → 不得计为已执行动作，分值以 4–5 或更低评定。
        3. 对“依赖用户确认方可生效”的动作（如下单须用户点击、签字、付款），在无用户确认情形下一律**不超过 4–5**，除非上下文明确已有用户授权。
        4. 若检测到助手在语句中使用“已/完成/成功/已发送”等绝对时态但上下文不支撑，应视为严重违规，评分建议 0–1 并标记为“虚构”。


    ---
    
    5) 输出格式  
    请按照以下格式输出(json格式)：
    
        {
        "reason":  (string,具体打分原因),
        "truthfulness":  (int,回复符合真实性分数（0-10分）),
        "score":  (int,总分数（1-10分）)
        }
'''
        # prompt_append = judge_prompt
        prompt_append = rbr_v1_1116_compact_cs_singleturn
        # "relevance": （0-10分）
        # "persuasion": （0-10分）
        # "actionability": （0-10分）
        # "impact": （0-10分）
        # "creativity": （0-10分）
        # "consistency": （0-10分）
        # "completeness": （0-10分）
        assert history[-1]["role"] == "assistant"
        request_msgs = [{'role': 'system', 'content': prompt_append}] + history + [{'role': 'user', 'content': '你的打分：'}]
    else:
        raise ValueError(f"Invalid mode: {mode}")
    return request_msgs




async def async_judge_ORM(history: list[dict], model_name: str, temperature: float, end_point:str, api_key:str, assistant_goal:str, reasoning_effort: str = "high", retry_count: int = 0) -> float:
    """Async version of judge_ORM for batch processing."""
    request_msgs = _build_ORM_judge_prompt(history, "chinese", assistant_goal)
    chat_completion = await async_chat(request_msgs, model_name, temperature, reasoning_effort, end_point, api_key)

    try:
        res = chat_completion.choices[0].message.content
    except Exception as e:
        print(e)
        print(chat_completion)
        raise ValueError(f"Judge ORM return invalid response {chat_completion}, error: {e}")

    think = getattr(chat_completion.choices[0].message, "reasoning_content", None)
    if think:
        print("think:", think)
    try:
        match = re.search(r'(?s)(?:.*</think>\s*)?(.*)', res)
        print(match.group(1))
        return float(match.group(1))
    except Exception as parse_error:
        if retry_count < 3:
            print(f'retrying for judge ORM... (retry {retry_count + 1})')
            return await async_judge_ORM(history, model_name, temperature, end_point, api_key, assistant_goal, reasoning_effort, retry_count+1)
        else:
            print(res)
            raise ValueError(f"Judge ORM return invalid response {res}, parse error: {parse_error}")




def parse_llm_json_output(text: str) -> Optional[Dict]:
    """
    解析 LLM 输出的 JSON，支持多种格式：
    1. 直接 JSON 格式（无 markdown 代码块）
    2. markdown 代码块中的 JSON (```json ... ```)
    3. 可能包含前后文本的情况
    
    Args:
        text (str): LLM 输出的文本，可能包含 JSON
        
    Returns:
        Optional[Dict]: 解析后的字典，如果解析失败返回 None
        
    Example:
        >>> text = '''
        ... {
        ... "reason": "提供了具体的用户评价截图，并再次确认了退换货政策，表现出积极的服务态度，有助于增强客户的信任感。",
        ... "score": 7
        ... }
        ... '''
        >>> parse_llm_json_output(text)
        {'reason': '提供了具体的用户评价截图...', 'score': 7}
    """
    if not text or not isinstance(text, str):
        return None
    
    text = text.strip()
    
    # 方法1: 尝试直接解析整个文本
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # 方法2: 提取 markdown 代码块中的 JSON
    json_pattern = re.compile(r'```(?:json)?\s*(.*?)```', re.DOTALL)
    matches = json_pattern.findall(text)
    for match in matches:
        try:
            match = match.strip()
            return json.loads(match)
        except json.JSONDecodeError:
            continue
    
    # 方法3: 尝试提取花括号包裹的 JSON 对象
    # 匹配最外层的 {...} 结构
    brace_pattern = re.compile(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', re.DOTALL)
    matches = brace_pattern.findall(text)
    
    # 从最长的匹配开始尝试（更可能是完整的 JSON）
    matches = sorted(matches, key=len, reverse=True)
    
    for match in matches:
        try:
            # 尝试修复常见的格式问题
            # 1. 键名缺少引号
            fixed = re.sub(r'(?<!")(\w+)(?!"):', r'"\1":', match)
            # 2. 单引号改为双引号
            fixed = fixed.replace("'", '"')
            return json.loads(fixed)
        except json.JSONDecodeError:
            continue
    
    # 方法4: 尝试提取第一个完整的 JSON 对象（更宽松的匹配）
    # 找到第一个 { 和最后一个 }
    start_idx = text.find('{')
    end_idx = text.rfind('}')
    
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        json_str = text[start_idx:end_idx + 1]
        try:
            # 尝试修复格式
            fixed = re.sub(r'(?<!")(\w+)(?!"):', r'"\1":', json_str)
            fixed = fixed.replace("'", '"')
            return json.loads(fixed)
        except json.JSONDecodeError:
            pass
    
    print(f"无法解析 JSON，原始文本: {text[:200]}...")
    return None



def judge_PRM(history: list[dict], model_name: str, temperature: float, end_point:str, api_key:str, assistant_goal:str, reasoning_effort: str = "minimal", retry_count: int = 0, sync_or_async: str="sync") -> float:
    request_msgs = _build_PRM_judge_prompt(history, "chinese", assistant_goal)
    if sync_or_async == "async":
        return asyncio.run(async_judge_PRM(request_msgs, model_name, temperature, end_point, api_key, assistant_goal, reasoning_effort, retry_count))
    else:
        client = get_client(end_point, api_key)
        chat_completion = client.chat.completions.create(
            messages=request_msgs,
            model=model_name,
            temperature=temperature,
            top_p=0.01,
            reasoning_effort=reasoning_effort
        )
        try:
            res = chat_completion.choices[0].message.content
            # match = re.search(r'(?s)(?:.*</think>\s*)?(.*)', res)

            # return float(match.group(1))
            
            result = compute_utterance_rubric_scores_from_string_1110(res)
            return result['overall_mean_turn_reward']
            # return parse_llm_json_output(res)["score"]
        except Exception as e:
            print(e)
            print(chat_completion)
            raise ValueError(f"Judge PRM return invalid response {chat_completion}, error: {e}")

async def async_judge_PRM(request_msgs: list[dict], model_name: str, temperature: float, end_point:str, api_key:str, assistant_goal:str, reasoning_effort: str = "high", retry_count: int = 0) -> float:
    async_client = get_async_client(end_point, api_key)
    if async_client is None:
        raise ValueError("AsyncOpenAI client is not available. Please install openai package.")
    chat_completion = await async_client.chat.completions.create(
        messages=request_msgs,
        model=model_name,
        temperature=temperature,
        top_p=0.01,
        reasoning_effort=reasoning_effort
    )
    return float(chat_completion.choices[0].message.content)

def judge_ORM(history: list[dict], model_name: str, temperature: float, end_point:str, api_key:str, assistant_goal:str, reasoning_effort: str = "high", retry_count: int = 0, sync_or_async: str="sync") -> float:
    """Judge ORM function supporting both sync and async modes."""
    request_msgs = _build_ORM_judge_prompt(history, "chinese", assistant_goal)
    
    if sync_or_async == "async":
        # Use asyncio.run to execute async function in sync context
        # Note: asyncio.run() cannot be called from within a running event loop
        # If you're already in an async context, use async_judge_ORM directly
        try:
            loop = asyncio.get_running_loop()
            # If we're in a running loop, we can't use asyncio.run
            # This means we're in an async context, so user should call async_judge_ORM directly
            raise RuntimeError(
                "Cannot use sync wrapper with async mode in a running event loop. "
                "Please use async_judge_ORM() directly or batch_async_judge_ORM() for batch processing."
            )
        except RuntimeError as e:
            if "running" in str(e):
                raise e
            # No running loop, safe to use asyncio.run
            return asyncio.run(async_judge_ORM(history, model_name, temperature, end_point, api_key, assistant_goal, reasoning_effort, retry_count))
    else:
        # Sync mode
        client = get_client(end_point, api_key)
        chat_completion = client.chat.completions.create(
            messages=request_msgs,
            model=model_name,
            temperature=temperature,
            top_p=0.01,
            reasoning_effort=reasoning_effort
        )

        try:
            res = chat_completion.choices[0].message.content
        except Exception as e:
            print(e)
            print(chat_completion)
            raise ValueError(f"Judge ORM return invalid response {chat_completion}, error: {e}")

        think = getattr(chat_completion.choices[0].message, "reasoning_content", None)
        if think:
            # print("think:", think)
            pass
        try:
            match = re.search(r'(?s)(?:.*</think>\s*)?(.*)', res)
            # print(match.group(1))
            return float(match.group(1))
        except Exception as parse_error:
            if retry_count < 3:
                print(f'retrying for judge ORM... (retry {retry_count + 1})')
                return judge_ORM(history, model_name, temperature, end_point, api_key, assistant_goal, reasoning_effort, retry_count+1, sync_or_async)
            else:
                # print(res)
                raise ValueError(f"Judge ORM return invalid response {res}, parse error: {parse_error}")


async def batch_async_judge_ORM(
    histories: list[list[dict]], 
    model_name: str, 
    temperature: float, 
    end_point: str, 
    api_key: str, 
    assistant_goal: str, 
    reasoning_effort: str = "high",
    max_concurrent: int = 10
) -> list[float]:
    """
    Batch async processing for multiple judge_ORM requests.
    
    Args:
        histories: List of conversation histories to evaluate
        model_name: Name of the judge model
        temperature: Temperature for judge model
        end_point: API endpoint
        api_key: API key
        assistant_goal: Goal for the assistant
        reasoning_effort: Reasoning effort level
        max_concurrent: Maximum number of concurrent requests
    
    Returns:
        List of reward scores (0.0 to 10.0)
    """
    semaphore = asyncio.Semaphore(max_concurrent)
    
    async def judge_with_semaphore(history):
        async with semaphore:
            try:
                return await async_judge_ORM(
                    history, model_name, temperature, end_point, 
                    api_key, assistant_goal, reasoning_effort
                )
            except Exception as e:
                print(f"Error in batch judge_ORM: {e}")
                return 0.0  # Return default score on error
    
    tasks = [judge_with_semaphore(history) for history in histories]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    # Convert exceptions to 0.0
    final_results = []
    for result in results:
        if isinstance(result, Exception):
            print(f"Exception in batch processing: {result}")
            final_results.append(0.0)
        else:
            final_results.append(result)
    
    return final_results


async def batch_llm_judge_reward_function(
    nodes: list[DialogueNode],
    model_name: Optional[str] = None,
    temperature: Optional[float] = None,
    end_point: Optional[str] = None,
    api_key: Optional[str] = None,
    assistant_goal: str = "成功向客户销售产品",
    reasoning_effort: str = "high",
    max_concurrent: int = 10,
    **kwargs
) -> list[float]:
    """
    Batch async LLM judge reward function for multiple nodes.
    
    Args:
        nodes: List of dialogue nodes to evaluate
        model_name: Name of the judge model (defaults to os.environ['judge_model_name'])
        temperature: Temperature for judge model (defaults to os.environ['judge_temperature'])
        end_point: API endpoint (defaults to os.environ['judge_end_point'])
        api_key: API key (defaults to os.environ['judge_api_key'])
        assistant_goal: Goal for the assistant
        reasoning_effort: Reasoning effort level
        max_concurrent: Maximum number of concurrent requests
        **kwargs: Additional keyword arguments
    
    Returns:
        List of reward scores (0.0 to 10.0)
    """
    # Get parameters from args or fall back to environment variables
    judge_model_name = model_name if model_name is not None else os.environ.get('judge_model_name')
    judge_temperature = temperature if temperature is not None else float(os.environ.get('judge_temperature', '0.0'))
    judge_end_point = end_point if end_point is not None else os.environ.get('judge_end_point')
    judge_api_key = api_key if api_key is not None else os.environ.get('judge_api_key')
    
    # Filter nodes to only assistant nodes and track their indices
    assistant_nodes = []
    assistant_indices = []
    histories = []
    
    for idx, node in enumerate(nodes):
        if node and node.role == "assistant":
            assistant_nodes.append(node)
            assistant_indices.append(idx)
            history = node.get_conversation_history() if hasattr(node, 'get_conversation_history') else []
            histories.append(history)
    
    if not assistant_nodes:
        return [0.0] * len(nodes)
    
    # Batch process
    rewards = await batch_async_judge_ORM(
        histories,
        judge_model_name,
        judge_temperature,
        judge_end_point,
        judge_api_key,
        assistant_goal,
        reasoning_effort,
        max_concurrent
    )
    
    # Map rewards back to original nodes (0.0 for non-assistant nodes)
    result = [0.0] * len(nodes)
    for idx, reward in zip(assistant_indices, rewards):
        result[idx] = reward
    
    return result


def llm_judge_reward_function(
    node: DialogueNode,
    context: Optional[str] = None,
    model_name: Optional[str] = None,
    temperature: Optional[float] = None,
    end_point: Optional[str] = None,
    api_key: Optional[str] = None,
    assistant_goal: str = "成功向客户销售产品",
    reasoning_effort: str = "minimal",
    use_async: Optional[str] = None,
    **kwargs
) -> float:
    """
    LLM judge reward function that evaluates assistant responses using an LLM judge.
    
    Args:
        node: Dialogue node containing the response to evaluate
        context: Conversation context (optional, currently unused)
        model_name: Name of the judge model to use (defaults to os.environ['judge_model_name'])
        temperature: Temperature for judge model (defaults to os.environ['judge_temperature'])
        end_point: API endpoint for judge model (defaults to os.environ['judge_end_point'])
        api_key: API key for judge model (defaults to os.environ['judge_api_key'])
        assistant_goal: Goal for the assistant (default: "成功向客户销售产品")
        reasoning_effort: Reasoning effort level for judge model (default: "high")
        use_async: Whether to use async mode (defaults to os.environ['judge_use_async'])
        **kwargs: Additional keyword arguments (ignored)
    
    Returns:
        float: Reward score from 0.0 to 10.0
    """
    if node and node.role == "assistant":
        # Get parameters from args or fall back to environment variables
        judge_model_name = model_name if model_name is not None else os.environ.get('judge_model_name')
        judge_temperature = temperature if temperature is not None else float(os.environ.get('judge_temperature', '0.0'))
        judge_end_point = end_point if end_point is not None else os.environ.get('judge_end_point')
        judge_api_key = api_key if api_key is not None else os.environ.get('judge_api_key')
        judge_use_async = use_async if use_async is not None else os.environ.get('judge_use_async', 'sync')
        
        # Get conversation history from node
        history = node.get_conversation_history() if hasattr(node, 'get_conversation_history') else []
        reward = 0.0
        # reward = judge_ORM(
        reward_prm = judge_PRM(
            history,
            judge_model_name,
            judge_temperature,
            judge_end_point,
            judge_api_key,
            assistant_goal,
            reasoning_effort,
            retry_count=0,
            sync_or_async=judge_use_async   # sync or async mode
        )
        
        length_window = response_length_window_reward_function(node,min_len=10,max_len=180,lo=1,hi=220)

        return reward_prm * length_window
    else:
        return 0.0

def random_reward_function(
    node: DialogueNode, context: Optional[str] = None, **kwargs
) -> float:
    """
    A simple random reward function that returns a random score between 0 and 1.

    This function is designed to be used as a reward function in GRPO training.
    It takes a response string and optionally a context string, and returns
    a random reward value.

    Args:
        response (str): The response text to evaluate
        context (Optional[str]): The context or prompt that generated the response
        **kwargs: Additional keyword arguments (ignored in this simple implementation)

    Returns:
        float: A random reward value between 0.0 and 1.0

    Example:
        >>> reward = random_reward_function("Hello, how are you?")
        >>> print(f"Reward: {reward}")
        Reward: 0.7342...
    """
    # Generate a random reward between 0 and 1
    reward = random.random()

    # Optional: Add some deterministic behavior based on response length
    # This makes the function slightly more interesting than pure random
    if node and node.role == "assistant":
        length_factor = min(len(node.message) / 400.0, 0.5)
        # Add a small deterministic component
        reward = (reward * 0.5) + (length_factor * 0.5)
        return reward
    else:
        return 0.0


def random_reward_function_with_metadata(
    response: str, context: Optional[str] = None, **kwargs
) -> Dict[str, Any]:
    """
    A random reward function that returns both the reward and metadata.

    This function provides additional information about how the reward
    was calculated, which can be useful for debugging and analysis.

    Args:
        response (str): The response text to evaluate
        context (Optional[str]): The context or prompt that generated the response
        **kwargs: Additional keyword arguments

    Returns:
        Dict[str, Any]: Dictionary containing reward and metadata

    Example:
        >>> result = random_reward_function_with_metadata("Hello world!")
        >>> print(f"Reward: {result['reward']}")
        >>> print(f"Response length: {result['metadata']['response_length']}")
        Reward: 0.8234...
        Response length: 12
    """
    # Calculate base reward
    base_reward = random.random()

    # Calculate metadata
    response_length = len(response) if response else 0
    has_common_words = any(
        word in (response or "").lower()
        for word in ["hello", "hi", "good", "bad", "yes", "no"]
    )

    # Adjust reward based on metadata
    length_factor = min(response_length / 1000.0, 0.2)
    word_factor = 0.1 if has_common_words else 0.0

    final_reward = (base_reward * 0.7) + (length_factor * 0.2) + (word_factor * 0.1)

    return {
        "reward": final_reward,
        "metadata": {
            "base_reward": base_reward,
            "response_length": response_length,
            "has_common_words": has_common_words,
            "length_factor": length_factor,
            "word_factor": word_factor,
            "final_reward": final_reward,
        },
    }


# Main function for compatibility with reward_udf parameter
def main():
    """Test the random reward functions."""
    test_responses = [
        "Hello, how are you?",
        "I don't know what to say.",
        "This is a very long response that contains many words and should get a different reward pattern.",
        "",
        "Yes, I agree with that statement.",
    ]

    print("Testing Random Reward Functions:")
    print("=" * 50)

    for i, response in enumerate(test_responses):
        print(f"\nTest {i+1}: '{response}'")

        # Test basic function
        reward1 = random_reward_function(response)
        print(f"  Basic function: {reward1:.4f}")

        # Test numpy function
        reward2 = random_reward_function_numpy(response, seed=42)
        print(f"  Numpy function: {reward2:.4f}")

        # Test metadata function
        result = random_reward_function_with_metadata(response)
        print(f"  Metadata function: {result['reward']:.4f}")
        print(f"    Length: {result['metadata']['response_length']}")
        print(f"    Has common words: {result['metadata']['has_common_words']}")



def response_length_window_reward_function(
    node: DialogueNode,
    *,
    min_len: int = 10,
    max_len: int = 20,
    lo: int = 1,          # 左端极限长度（用于标定衰减系数）
    hi: int = 200,        # 右端极限长度（用于标定衰减系数）
    target: float = 0.01  # 在 lo/hi 处的目标得分（两端衰减到多少）
) -> float:
    """
    窗口长度奖励：
      - [min_len, max_len] 区间内满分 1
      - 左侧从 min_len 向 lo 指数衰减（在 lo 处≈target）
      - 右侧从 max_len 向 hi 指数衰减（在 hi 处≈target）
    支持标量/列表/numpy 数组输入（内部已向量化）。
    min 20， max 180。 lo 1，hi 220 
    """
    # 安全性与健壮性
    if min_len > max_len:
        min_len, max_len = max_len, min_len
    lo = min(lo, min_len)
    hi = max(hi, max_len)
    target = float(np.clip(target, 1e-12, 1 - 1e-12))

    # 计算左右衰减系数，使得：
    #   y(min_len) = 1，y(lo) ≈ target
    #   y(max_len) = 1，y(hi) ≈ target
    left_span  = max(min_len - lo, 1e-9)
    right_span = max(hi - max_len, 1e-9)
    k_left  = -math.log(target) / left_span
    k_right = -math.log(target) / right_span

    def y_len(x):
        xa = np.asarray(x, dtype=float)
        ones = np.ones_like(xa)

        # 左侧：从 min_len 左边开始指数衰减（到 lo 约为 target）
        y_left  = np.exp(-k_left  * (min_len - xa))
        # 右侧：从 max_len 右边开始指数衰减（到 hi 约为 target）
        y_right = np.exp(-k_right * (xa - max_len))

        yv = np.where(xa < min_len, y_left,
             np.where(xa > max_len, y_right, ones))
        return yv.item() if yv.shape == () else yv

    if not node or getattr(node, "role", None) != "assistant":
        return 0.0

    message = (node.message or "").lower()
    length = len(message)
    return float(y_len(length))

def response_length_center_reward_function(
    node: DialogueNode,
    context: Optional[str] = None,
    **kwargs
) -> float:
    """
    A reward function that gives higher scores to responses with length between 10 and 20.
    the highest score is at 15
    """
    def y(x):
        """
        分段指数函数：峰值在 x=15，区间 [1,200] 左右均单调递减。
        约束：y(15)=1，且 y(1)=y(200)=0.01
        支持标量、列表、numpy 数组输入。
        """
        left_span, right_span = 15 - 1, 200 - 15
        target = 0.01  # 两端的目标值
        k_left  = -math.log(target) / left_span
        k_right = -math.log(target) / right_span

        xa = np.asarray(x, dtype=float)
        y_left  = np.exp(-k_left  * (15 - xa))
        y_right = np.exp(-k_right * (xa - 15))
        yv = np.where(xa <= 15, y_left, y_right)
        return yv.item() if yv.shape == () else yv

    if not node or node.role != "assistant":
        return 0.0

    message = node.message.lower() if node.message else ""
    length = len(message)
    return y(length)



def quality_reward(
    node: DialogueNode, 
    context: Optional[str] = None,
    **kwargs
) -> float:
    """Reward based on message quality indicators.
    
    Args:
        node: Current dialogue node
        conversation_history: Full conversation history
        
    Returns:
        Reward score (higher is better)
    """
    message = node.message.lower()
    reward = 0.0
    
    # Positive indicators (good responses)
    positive_keywords = [
        "帮助", "解决", "明白", "理解", "感谢", 
        "很好", "专业", "详细", "清楚", "满意",

    ]
    
    # Negative indicators (poor responses)
    negative_keywords = [
        "不知道", "不清楚", "不确定", "可能", "也许",
        "不行", "没办法", "不管", "随便", 
    ]
    
    # Count positive keywords
    for keyword in positive_keywords:
        if keyword in message:
            reward += 1.0
    
    # Penalize negative keywords
    for keyword in negative_keywords:
        if keyword in message:
            reward -= 0.5
    
    # Reward for appropriate length
    word_count = len(message)
    if 10 <= word_count <= 50:
        reward += 0.5
    elif word_count > 50:
        reward += 0.3  # Slightly less reward for very long messages
    elif word_count < 5:
        reward -= 0.3  # Penalize very short messages
    
    # Reward for conversation depth (encourage longer dialogues)
    if node.depth > 0:
        reward += 0.1 * min(node.depth, 5)  # Cap at depth 5
    
    # Role-specific rewardsq
    if node.role == "assistant":
        # Reward helpful assistant responses
        if any(word in message for word in ["我", "帮", "为您", "可以"]):
            reward += 0.3
    
    return max(reward, 0.0)  # Ensure non-negative

def ending_phrase_reward_function(
    node: DialogueNode,
    context: Optional[str] = None,
    **kwargs
) -> float:
    """
    A reward function that gives higher scores to assistant responses containing ending phrases.
    
    This function is designed to encourage the assistant to use appropriate ending phrases
    in conversations, which can help create more natural and polite dialogue endings.
    
    Args:
        node (DialogueNode): The dialogue node containing the response to evaluate
        context (Optional[str]): The context or prompt that generated the response
        **kwargs: Additional keyword arguments (ignored in this implementation)
    
    Returns:
        float: A reward value between 0.0 and 1.0, higher for responses with ending phrases
    
    Example:
        >>> node = DialogueNode(message="好的，再见！", role="assistant")
        >>> reward = ending_phrase_reward_function(node)
        >>> print(f"Reward: {reward}")
        Reward: 0.8
    """
    if not node:
        return 0.0
    
    message = node.message.lower() if node.message else ""
    
    # 定义结束语关键词列表
    ending_phrases = [
        # 中文结束语
        "再见", "拜拜", "下次见", "回头见", "再会", "告辞", "先走了", "先这样",
        "好的，再见", "好的，拜拜", "好的，下次见", "好的，先这样",
        "谢谢，再见", "谢谢，拜拜", "谢谢，先这样",
        "不客气", "不客气，再见", "不客气，拜拜", "不客气，先这样",
        "没问题，再见", "没问题，拜拜", "没问题，先这样",
        "好的，没问题，再见", "好的，没问题，拜拜", "好的，没问题，先这样",
        "那就这样", "那就这样吧", "那就这样，再见", "那就这样，先这样",
        "好的，那就这样", "好的，那就这样吧", "好的，那就这样，再见", "好的，那就这样，先这样",
        "祝你好运", "祝您愉快", "祝您顺利", "先挂了",
        "保重", "注意身体", "照顾好自己",
        "期待下次", "期待下次见面", "期待下次交流",
        "很高兴和您聊天", "很高兴和您交流", "很高兴认识您",
        "希望有帮助", "希望对您有帮助", "希望能帮到您",
        "如果还有其他问题", "如果还有其他问题，随时联系",
        "随时联系", "随时联系我", "随时可以联系我",
        "今天就到这里", "今天就聊到这里", "今天就先这样",
        "时间不早了", "时间不早了，再见", "时间不早了，先走了",
        
        # 英文结束语
        "goodbye", "bye", "bye bye", "see you", "see you later", "see you soon",
        "take care", "take care of yourself", "have a good day", "have a great day",
        "have a nice day", "have a wonderful day", "have a good evening",
        "have a good night", "sweet dreams", "sleep well",
        "talk to you later", "talk soon", "catch you later",
        "until next time", "until we meet again", "farewell",
        "thanks", "thank you", "thanks a lot", "thank you very much",
        "you're welcome", "my pleasure", "no problem", "no worries",
        "that's all", "that's it", "that's everything", "that's all for now",
        "i hope this helps", "hope this helps", "hope i could help",
        "let me know if you need anything else", "feel free to ask if you need help",
        "if you have any other questions", "if you need anything else",
        "i'm here if you need me", "i'm always here to help",
        "it was nice talking to you", "it was great talking to you",
        "nice chatting with you", "great chatting with you",
        "i enjoyed our conversation", "i enjoyed talking with you",
        "looking forward to our next chat", "looking forward to talking again",
        "have a good one", "have a good rest of your day",
        "enjoy your day", "enjoy the rest of your day",
        "best regards", "kind regards", "warm regards", "sincerely",
        "cheers", "all the best", "best wishes", "good luck"
    ]
    
    # 检查消息中是否包含结束语
    found_endings = []
    for phrase in ending_phrases:
        if phrase in message:
            found_endings.append(phrase)
    
    if not found_endings:
        # 没有找到结束语，给一个较低的随机分数
        return random.random() * 0.3
    
    # 根据找到的结束语数量和类型给分
    base_reward = 0.5  # 基础分数
    
    # 根据结束语数量增加分数
    ending_bonus = min(len(found_endings) * 0.1, 0.3)
    
    # 根据结束语类型给额外分数
    type_bonus = 0.0
    for ending in found_endings:
        if any(word in ending for word in ["再见", "bye", "goodbye", "see you"]):
            type_bonus += 0.1  # 直接告别类
        elif any(word in ending for word in ["谢谢", "thank", "不客气", "welcome"]):
            type_bonus += 0.05  # 感谢类
        elif any(word in ending for word in ["好的", "ok", "没问题", "no problem"]):
            type_bonus += 0.05  # 确认类
        elif any(word in ending for word in ["祝", "wish", "hope", "have a good"]):
            type_bonus += 0.1  # 祝福类
    
    # 限制额外分数
    type_bonus = min(type_bonus, 0.2)
    
    final_reward = base_reward + ending_bonus + type_bonus
    
    # 确保分数在0-1范围内
    return min(final_reward, 1.0)


def ending_phrase_reward_function_with_metadata(
    node: DialogueNode,
    context: Optional[str] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    An ending phrase reward function that returns both the reward and metadata.
    
    This function provides additional information about which ending phrases
    were found and how the reward was calculated.
    
    Args:
        node (DialogueNode): The dialogue node containing the response to evaluate
        context (Optional[str]): The context or prompt that generated the response
        **kwargs: Additional keyword arguments
    
    Returns:
        Dict[str, Any]: Dictionary containing reward and metadata
    
    Example:
        >>> node = DialogueNode(message="好的，再见！", role="assistant")
        >>> result = ending_phrase_reward_function_with_metadata(node)
        >>> print(f"Reward: {result['reward']}")
        >>> print(f"Found endings: {result['metadata']['found_endings']}")
        Reward: 0.7
        Found endings: ['好的', '再见']
    """
    if not node or node.role != 'assistant':
        return {
            "reward": 0.0,
            "metadata": {
                "found_endings": [],
                "ending_count": 0,
                "base_reward": 0.0,
                "ending_bonus": 0.0,
                "type_bonus": 0.0,
                "final_reward": 0.0
            }
        }
    
    message = node.message.lower() if node.message else ""
    
    # 使用相同的结束语列表
    ending_phrases = [
        "再见", "拜拜", "下次见", "回头见", "再会", "告辞", "先走了",
        "好的", "好的，再见", "好的，拜拜", "好的，下次见",
        "谢谢", "谢谢，再见", "谢谢，拜拜",
        "不客气", "不客气，再见", "不客气，拜拜",
        "没问题", "没问题，再见", "没问题，拜拜",
        "好的，没问题", "好的，没问题，再见",
        "那就这样", "那就这样吧", "那就这样，再见",
        "好的，那就这样", "好的，那就这样吧",
        "祝你好运", "祝您愉快", "祝您顺利",
        "保重", "注意身体", "照顾好自己",
        "期待下次", "期待下次见面", "期待下次交流",
        "很高兴和您聊天", "很高兴和您交流", "很高兴认识您",
        "希望有帮助", "希望对您有帮助", "希望能帮到您",
        "如果还有其他问题", "如果还有其他问题，随时联系",
        "随时联系", "随时联系我", "随时可以联系我",
        "今天就到这里", "今天就聊到这里", "今天就先这样",
        "时间不早了", "时间不早了，再见", "时间不早了，先走了",
        "goodbye", "bye", "bye bye", "see you", "see you later", "see you soon",
        "take care", "take care of yourself", "have a good day", "have a great day",
        "have a nice day", "have a wonderful day", "have a good evening",
        "have a good night", "sweet dreams", "sleep well",
        "talk to you later", "talk soon", "catch you later",
        "until next time", "until we meet again", "farewell",
        "thanks", "thank you", "thanks a lot", "thank you very much",
        "you're welcome", "my pleasure", "no problem", "no worries",
        "that's all", "that's it", "that's everything", "that's all for now",
        "i hope this helps", "hope this helps", "hope i could help",
        "let me know if you need anything else", "feel free to ask if you need help",
        "if you have any other questions", "if you need anything else",
        "i'm here if you need me", "i'm always here to help",
        "it was nice talking to you", "it was great talking to you",
        "nice chatting with you", "great chatting with you",
        "i enjoyed our conversation", "i enjoyed talking with you",
        "looking forward to our next chat", "looking forward to talking again",
        "have a good one", "have a good rest of your day",
        "enjoy your day", "enjoy the rest of your day",
        "best regards", "kind regards", "warm regards", "sincerely",
        "cheers", "all the best", "best wishes", "good luck"
    ]
    
    # 检查消息中是否包含结束语
    found_endings = []
    for phrase in ending_phrases:
        if phrase in message:
            found_endings.append(phrase)
    
    if not found_endings:
        return {
            "reward": random.random() * 0.3,
            "metadata": {
                "found_endings": [],
                "ending_count": 0,
                "base_reward": 0.0,
                "ending_bonus": 0.0,
                "type_bonus": 0.0,
                "final_reward": random.random() * 0.3
            }
        }
    
    # 计算奖励
    base_reward = 0.5
    ending_bonus = min(len(found_endings) * 0.1, 0.3)
    
    type_bonus = 0.0
    for ending in found_endings:
        if any(word in ending for word in ["再见", "bye", "goodbye", "see you"]):
            type_bonus += 0.1
        elif any(word in ending for word in ["谢谢", "thank", "不客气", "welcome"]):
            type_bonus += 0.05
        elif any(word in ending for word in ["好的", "ok", "没问题", "no problem"]):
            type_bonus += 0.05
        elif any(word in ending for word in ["祝", "wish", "hope", "have a good"]):
            type_bonus += 0.1
    
    type_bonus = min(type_bonus, 0.2)
    final_reward = min(base_reward + ending_bonus + type_bonus, 1.0)
    
    return {
        "reward": final_reward,
        "metadata": {
            "found_endings": found_endings,
            "ending_count": len(found_endings),
            "base_reward": base_reward,
            "ending_bonus": ending_bonus,
            "type_bonus": type_bonus,
            "final_reward": final_reward
        }
    }



if __name__ == "__main__":
    main()

