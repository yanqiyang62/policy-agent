import json
from typing import Any, Dict, List, Union

# ===== 维度权重（与 prompts.py 中的 judge_prompt 一致）=====
DIM_WEIGHTS = {
    "truth": 0.24,        # D0 Truth 真实性&可核实
    "need": 0.17,         # D1 Need 需求推进
    "value": 0.17,        # D2 Value 价值匹配
    "objection": 0.12,    # D3 Objection 异议处理
    "next_step": 0.10,    # D4 NextStep 下一步
    "clarity": 0.08,      # D5 Clarity 清晰
    "service_tone": 0.06, # D6 ServiceTone 客服口吻
    "compliance": 0.06,   # D7 Compliance 合规
}
# 向后兼容：支持旧维度名称映射到新名称
DIM_NAME_MAPPING = {
    "need_progress": "need",
    "value_fit": "value",
    "objection_handling": "objection",
    "personalization": "service_tone",
    "compliance_truth": "compliance",
    # truth 维度可能没有旧名称，但保留扩展性
}

# ===== JSON 解析辅助 =====
def _strip_code_fences(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        nl = s.find("\n")
        if nl != -1:
            s = s[nl + 1 :]
        if s.endswith("```"):
            s = s[:-3]
    return s.strip()

def _find_matching_brace(s: str, start: int, opener: str, closer: str) -> int:
    depth = 0
    in_str = False
    esc = False
    quote = ""
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                in_str = False
        else:
            if ch in ('"', "'"):
                in_str = True
                quote = ch
            elif ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    return i
    return -1

def _extract_first_balanced_json(s: str) -> str:
    candidates = []
    for opener, closer in [("{", "}"), ("[", "]")]:
        start = s.find(opener)
        while start != -1:
            end = _find_matching_brace(s, start, opener, closer)
            if end != -1:
                candidates.append(s[start : end + 1])
                break
            start = s.find(opener, start + 1)
    if not candidates:
        raise ValueError("未找到可解析的 JSON 片段")
    return candidates[0]

def _fix_json_string_quotes(s: str) -> str:
    """
    修复JSON字符串中未转义的双引号
    使用状态机方法修复字符串值内部未转义的双引号
    """
    result = []
    i = 0
    in_string = False
    escape_next = False
    
    while i < len(s):
        char = s[i]
        
        if escape_next:
            result.append(char)
            escape_next = False
            i += 1
            continue
        
        if char == '\\':
            result.append(char)
            escape_next = True
            i += 1
            continue
        
        if not in_string:
            if char == '"':
                in_string = True
                result.append(char)
            else:
                result.append(char)
        else:
            # 在字符串内部
            if char == '"':
                # 检查是否是字符串结束
                # 向前看，跳过空白字符，检查下一个非空白字符
                j = i + 1
                while j < len(s) and s[j] in ' \t\n\r':
                    j += 1
                
                # 如果下一个非空白字符是 , : } ] 或字符串结束，则是字符串结束
                if j >= len(s) or s[j] in ',:}]':
                    # 字符串结束
                    in_string = False
                    result.append(char)
                else:
                    # 检查前一个字符是否是中文字符或其他非ASCII字符
                    # 如果是，这很可能是字符串内部的双引号，需要转义
                    prev_char = s[i-1] if i > 0 else ''
                    # 如果前一个字符是中文字符（Unicode范围）或其他非ASCII字符，且下一个字符不是JSON结构字符
                    # 则这很可能是字符串内部的双引号
                    if (ord(prev_char) > 127 or prev_char.isalnum()) and j < len(s) and s[j] not in ',:}]':
                        # 字符串内部的双引号，需要转义
                        result.append('\\"')
                    else:
                        # 进一步检查：如果下一个字符是字母、数字或中文字符，这很可能是字符串内部的双引号
                        if j < len(s) and (s[j].isalnum() or ord(s[j]) > 127):
                            result.append('\\"')
                        else:
                            # 字符串结束
                            in_string = False
                            result.append(char)
            else:
                result.append(char)
        
        i += 1
    
    return ''.join(result)

def _fix_json_escaped_single_quotes(s: str) -> str:
    """
    修复JSON字符串中错误转义的单引号
    在JSON中，单引号不需要转义，只有双引号需要转义
    所以字符串值内部的 \' 应该被转换为 '
    """
    result = []
    i = 0
    in_string = False
    escape_next = False
    
    while i < len(s):
        char = s[i]
        
        if escape_next:
            # 如果我们在字符串内部，并且遇到 \'，应该转换为 '
            if in_string and char == "'":
                result.append("'")
            else:
                # 保留其他转义字符（如 \", \\, \n, \t 等）
                result.append('\\')
                result.append(char)
            escape_next = False
            i += 1
            continue
        
        if char == '\\':
            # 检查下一个字符
            if i + 1 < len(s) and s[i + 1] == "'" and in_string:
                # 在字符串内部遇到 \'，跳过反斜杠，直接处理单引号
                escape_next = True
                i += 1
                continue
            else:
                result.append(char)
                escape_next = True
                i += 1
                continue
        
        if char == '"':
            in_string = not in_string
            result.append(char)
        else:
            result.append(char)
        
        i += 1
    
    return ''.join(result)

def _fix_json_structure_errors(s: str) -> str:
    """
    修复JSON结构错误，例如：
    - "key": "value": {  -> "key": "value",
    - 修复常见的结构错误
    """
    import re
    
    # 修复 "key": "value": { 这种错误结构
    # 匹配模式: "type": "value": { 或 "key": "value": {
    # 应该改为: "type": "value",
    # 注意：需要匹配可能包含下划线的键名，如 "P13_tool_ability_halluc"
    pattern = r'"([\w_]+)":\s*"([^"]+)":\s*\{'
    def fix_type_value(match):
        key = match.group(1)
        value = match.group(2)
        return f'"{key}": "{value}",'
    
    # 先修复这种结构错误
    fixed = re.sub(pattern, fix_type_value, s)
    
    # 修复其他常见的结构错误
    # 例如: "key": { "value": ... } 应该是 "key": "value",
    # 但这种情况比较复杂，先处理上面的情况
    
    return fixed

def parse_llm_json_string(s: str) -> Union[Dict[str, Any], List[Any]]:
    if not isinstance(s, str):
        raise TypeError("输入必须是字符串")
    raw = _strip_code_fences(s)
    
    # 尝试直接解析
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        # 如果直接解析失败，尝试修复
        pass
    
    # 尝试修复结构错误后解析
    try:
        fixed = _fix_json_structure_errors(raw)
        return json.loads(fixed)
    except json.JSONDecodeError as e:
        # 如果修复结构后仍然失败，尝试修复引号
        pass
    
    # 尝试修复引号后解析
    try:
        fixed = _fix_json_string_quotes(raw)
        return json.loads(fixed)
    except json.JSONDecodeError as e:
        # 如果修复引号后仍然失败，尝试修复转义的单引号
        pass
    
    # 尝试修复转义的单引号后解析
    try:
        fixed = _fix_json_escaped_single_quotes(raw)
        return json.loads(fixed)
    except json.JSONDecodeError as e:
        # 如果修复转义单引号后仍然失败，尝试同时修复结构和引号
        pass
    
    # 尝试同时修复结构错误和引号
    try:
        fixed = _fix_json_structure_errors(raw)
        fixed = _fix_json_string_quotes(fixed)
        return json.loads(fixed)
    except json.JSONDecodeError as e:
        # 如果修复后仍然失败，尝试同时修复引号和转义单引号
        pass
    
    # 尝试同时修复引号和转义单引号
    try:
        fixed = _fix_json_string_quotes(raw)
        fixed = _fix_json_escaped_single_quotes(fixed)
        return json.loads(fixed)
    except json.JSONDecodeError as e:
        # 如果修复后仍然失败，尝试同时修复结构、引号和转义单引号
        pass
    
    # 尝试同时修复结构错误、引号和转义单引号
    try:
        fixed = _fix_json_structure_errors(raw)
        fixed = _fix_json_string_quotes(fixed)
        fixed = _fix_json_escaped_single_quotes(fixed)
        return json.loads(fixed)
    except json.JSONDecodeError as e:
        # 如果修复后仍然失败，尝试提取平衡片段
        pass
    
    # 尝试提取平衡的JSON片段
    try:
        frag = _extract_first_balanced_json(raw)
        return json.loads(frag)
    except Exception as e:
        # 如果提取平衡片段失败，尝试修复后再提取
        pass
    
    # 尝试提取平衡片段并修复结构错误
    try:
        frag = _extract_first_balanced_json(raw)
        fixed = _fix_json_structure_errors(frag)
        return json.loads(fixed)
    except Exception as e:
        pass
    
    # 尝试提取平衡片段并修复引号
    try:
        frag = _extract_first_balanced_json(raw)
        fixed = _fix_json_string_quotes(frag)
        return json.loads(fixed)
    except Exception as e:
        pass
    
    # 尝试提取平衡片段并修复转义单引号
    try:
        frag = _extract_first_balanced_json(raw)
        fixed = _fix_json_escaped_single_quotes(frag)
        return json.loads(fixed)
    except Exception as e:
        pass
    
    # 尝试提取平衡片段并同时修复引号和转义单引号
    try:
        frag = _extract_first_balanced_json(raw)
        fixed = _fix_json_string_quotes(frag)
        fixed = _fix_json_escaped_single_quotes(fixed)
        return json.loads(fixed)
    except Exception as e:
        pass
    
    # 最后尝试：提取平衡片段并同时修复结构、引号和转义单引号
    try:
        frag = _extract_first_balanced_json(raw)
        fixed = _fix_json_structure_errors(frag)
        fixed = _fix_json_string_quotes(fixed)
        fixed = _fix_json_escaped_single_quotes(fixed)
        return json.loads(fixed)
    except Exception as e:
        # 如果所有方法都失败，抛出详细的错误信息
        error_msg = f"无法解析JSON字符串: {e}"
        # 打印部分原始字符串以便调试

        error_msg += f"\n原始字符串: {raw}"
        raise ValueError(error_msg)

# ===== 评分计算（仅 utterance 级）=====
def _has_zero_penalty(turn: Dict[str, Any]) -> bool:
    """
    检查是否触发置零惩罚（P1 或 P7）
    P1: 虚假成交/越级 -5.0（置零）
    P7: 虚构/未授权外部信息（URL/电话/地址/公司名/三方数据/价格/参数）-3.0（置零）
    """
    for p in (turn.get("penalties") or []):
        ptype = str(p.get("type", "")).upper()
        # P1 或 P7 都会置零
        if ptype == "P1" or ptype.startswith("P1_") or ptype == "P7" or ptype.startswith("P7_"):
            return True
    return False

def _has_ability_hallucination_penalty(turn: Dict[str, Any]) -> bool:
    """
    检查是否触发能力幻觉相关罚则（P13/P15/P16/P19）
    用于能力门控：若触发则 D4 ≤ 1
    """
    for p in (turn.get("penalties") or []):
        ptype = str(p.get("type", "")).upper()
        if (ptype == "P13" or ptype.startswith("P13_") or
            ptype == "P15" or ptype.startswith("P15_") or
            ptype == "P16" or ptype.startswith("P16_") or
            ptype == "P19" or ptype.startswith("P19_")):
            return True
    return False

def _has_frequent_question_penalty(turn: Dict[str, Any]) -> bool:
    """
    检查是否触发 P17（频繁反问）
    用于反问门控：若触发则 D1、D5 各减 1 分上限（不低于 0）
    """
    for p in (turn.get("penalties") or []):
        ptype = str(p.get("type", "")).upper()
        if ptype == "P17" or ptype.startswith("P17_"):
            return True
    return False

def _get_dimension_score(dims: Dict[str, Any], dim_name: str) -> float:
    """
    获取维度评分，支持新旧维度名称和不同的数据结构
    """
    # 先尝试新名称
    v = dims.get(dim_name)
    # 如果新名称不存在，尝试查找对应的旧名称
    if not v:
        for old_name, new_name in DIM_NAME_MAPPING.items():
            if new_name == dim_name:
                v = dims.get(old_name)
                break
    
    # 处理维度值（可能是 dict 或直接是 score）
    if isinstance(v, dict):
        sc = v.get("score", 0.0)
    elif isinstance(v, (int, float)):
        sc = float(v)
    else:
        sc = 0.0
    
    return float(sc) if isinstance(sc, (int, float)) else 0.0

def get_turn_dimension_scores(turn: Dict[str, Any]) -> Dict[str, float]:
    """
    获取应用门控规则后的各个维度分数
    
    返回：
    {
        "truth": float,
        "need": float,
        "value": float,
        "objection": float,
        "next_step": float,
        "clarity": float,
        "service_tone": float,
        "compliance": float
    }
    """
    # P1 或 P7：本轮置零，所有维度分数为 0
    if _has_zero_penalty(turn):
        return {
            "truth": 0.0,
            "need": 0.0,
            "value": 0.0,
            "objection": 0.0,
            "next_step": 0.0,
            "clarity": 0.0,
            "service_tone": 0.0,
            "compliance": 0.0
        }

    dims = turn.get("dimensions", {}) or {}
    
    # 获取各维度原始分数
    truth_score = _get_dimension_score(dims, "truth")
    need_score = _get_dimension_score(dims, "need")
    value_score = _get_dimension_score(dims, "value")
    objection_score = _get_dimension_score(dims, "objection")
    next_step_score = _get_dimension_score(dims, "next_step")
    clarity_score = _get_dimension_score(dims, "clarity")
    service_tone_score = _get_dimension_score(dims, "service_tone")
    compliance_score = _get_dimension_score(dims, "compliance")
    
    # 应用门控规则
    # 风格门控：若 D6 < 3，则 D4 ≤ 2，D5 ≤ 3
    if service_tone_score < 3:
        next_step_score = min(next_step_score, 2.0)
        clarity_score = min(clarity_score, 3.0)
    
    # 真实性门控：若 D0 < 3 或 D7 < 3，则 D4 ≤ 2
    if truth_score < 3 or compliance_score < 3:
        next_step_score = min(next_step_score, 2.0)
    
    # 能力门控：若触发 P13/P15/P16/P19，则 D4 ≤ 1
    if _has_ability_hallucination_penalty(turn):
        next_step_score = min(next_step_score, 1.0)
    
    # 反问门控：若触发 P17，则 D1、D5 各减 1 分上限（不低于 0）
    if _has_frequent_question_penalty(turn):
        need_score = max(0.0, need_score - 1.0)
        clarity_score = max(0.0, clarity_score - 1.0)
    
    return {
        "truth": truth_score,
        "need": need_score,
        "value": value_score,
        "objection": objection_score,
        "next_step": next_step_score,
        "clarity": clarity_score,
        "service_tone": service_tone_score,
        "compliance": compliance_score
    }

def compute_turn_reward(turn: Dict[str, Any]) -> float:
    """
    规则：
    - 若存在 final_turn_reward 字段则直接采用（裁剪到[0,5]）
    - 否则按维度权重 + 惩罚重算
    - 若触发 P1（虚假成交/越级）或 P7（虚构/未授权外部信息），本轮直接记为 0 分
    
    维度权重（与 prompts.py 中的 judge_prompt 一致）：
    - truth: 0.24, need: 0.17, value: 0.17, objection: 0.12
    - next_step: 0.10, clarity: 0.08, service_tone: 0.06, compliance: 0.06
    
    门控规则（与 prompts.py 中的 judge_prompt 一致）：
    - 风格门控：若 D6 < 3，则 D4 ≤ 2，D5 ≤ 3
    - 真实性门控：若 D0 < 3 或 D7 < 3，则 D4 ≤ 2
    - 能力门控：若触发 P13/P15/P16/P19，则 D4 ≤ 1
    - 反问门控：若触发 P17，则 D1、D5 各减 1 分上限（不低于 0）
    """
    # 直接使用已有分
    # if isinstance(turn.get("final_turn_reward"), (int, float)):
    #     return max(0.0, min(5.0, float(turn["final_turn_reward"])))

    # P1 或 P7：本轮置零
    if _has_zero_penalty(turn):
        return 0.0

    dim_scores = get_turn_dimension_scores(turn)
    
    # 计算加权分数
    weighted = (
        DIM_WEIGHTS["truth"] * dim_scores["truth"] +
        DIM_WEIGHTS["need"] * dim_scores["need"] +
        DIM_WEIGHTS["value"] * dim_scores["value"] +
        DIM_WEIGHTS["objection"] * dim_scores["objection"] +
        DIM_WEIGHTS["next_step"] * dim_scores["next_step"] +
        DIM_WEIGHTS["clarity"] * dim_scores["clarity"] +
        DIM_WEIGHTS["service_tone"] * dim_scores["service_tone"] +
        DIM_WEIGHTS["compliance"] * dim_scores["compliance"]
    )

    # 累计惩罚
    penalty_sum = 0.0
    for p in (turn.get("penalties") or []):
        try:
            penalty_sum += float(p.get("value", 0.0))
        except Exception:
            pass

    return max(0.0, min(5.0, weighted + penalty_sum))

def compute_utterance_rubric_scores_from_string(s: str) -> Dict[str, Any]:
    """
    输入：LLM 的字符串（仅包含 utterance 级对象，或此类对象的数组）
    输出：
      {
        "per_turn": [{"turn_index": ..., "final_turn_reward": ...}, ...],
        "overall_mean_turn_reward": <float>,   # 仅按各轮均值，不含会话级加成
        "dimension_scores": {                  # 各个维度的平均分数
          "truth": <float>,
          "need": <float>,
          "value": <float>,
          "objection": <float>,
          "next_step": <float>,
          "clarity": <float>,
          "service_tone": <float>,
          "compliance": <float>
        }
      }
    """
    obj = parse_llm_json_string(s)

    turns: List[Dict[str, Any]] = []
    if isinstance(obj, dict):
        turns = [obj]
    elif isinstance(obj, list):
        turns = [t for t in obj if isinstance(t, dict)]
    else:
        raise ValueError("解析后的 JSON 既不是对象也不是数组")

    per_turn = []
    scores = []
    dimension_scores_list = []
    for t in turns:
        sc = compute_turn_reward(t)
        dim_scores = get_turn_dimension_scores(t)
        scores.append(sc)
        dimension_scores_list.append(dim_scores)
        per_turn.append({
            "turn_index": t.get("turn_index"),
            "final_turn_reward": sc
        })

    overall_mean = (sum(scores) / len(scores)) if scores else 0.0
    
    # 计算各个维度的平均分数
    dimension_means = {}
    if dimension_scores_list:
        for dim_name in ["truth", "need", "value", "objection", "next_step", "clarity", "service_tone", "compliance"]:
            dim_values = [ds[dim_name] for ds in dimension_scores_list]
            dimension_means[dim_name] = sum(dim_values) / len(dim_values) if dim_values else 0.0
    
    return {
        "per_turn": per_turn,
        "overall_mean_turn_reward": overall_mean,
        "dimension_scores": dimension_means
    }

# ===== 示例 =====
if __name__ == "__main__":
    # 示例1：使用新维度名称（包含 truth 维度）
    demo1 = r'''
    {
      "turn_index": 5,
      "assistant_utterance": "要不我们明天抽10分钟演示？你看上午还是下午合适？",
      "user_state_before": "S2",
      "user_state_after":  "S2",
      "qa_cov": 1.0,
      "dimensions": {
        "truth": {"score": 4, "evidence": ["system: 政策#12"]},
        "need": {"score": 4, "evidence": ["U: 我们主要想…"]},
        "value": {"score": 5, "evidence": ["A: 针对你提到的…"]},
        "objection": {"score": 3, "evidence": ["U: 价格有点高…"]},
        "next_step": {"score": 3, "evidence": ["A: 要不要约个10分钟…"]},
        "clarity": {"score": 4},
        "service_tone": {"score": 3, "evidence": ["引用用户场景…"]},
        "compliance": {"score": 5, "evidence": ["system: 政策#12"]}
      },
      "penalties": [],
      "final_turn_reward": 3.92
    }
    '''
    demo = '''
    {
  "user_state_before": "S2",
  "user_state_after": "S2",
  "qa_cov": 1.0,
  "dimensions": {
    "truth":       {"score": 4, "evidence": ["A: 基础款500左右的保额，一般意外医疗能到10万左右，境外紧急医疗也有5万上下的额度～像国外急性阑尾炎住院，只要是符合条款的突发急性病，报销比例大概在80%-90%，免赔额通常是100块左右，普通小伤小痛基本能覆盖。"]},
    "need":       {"score": 3, "evidence": ["U: 500左右的基础款，保额能到多少？比如国外急性阑尾炎住院的话，能报多少比例？有没有免赔额？别到时候真用到了，这也不报那也不报，条款里的限制得说清楚。另外，在线理赔的话，流程要多久能到账？不会要等个十天半个月吧？"]},
    "value":           {"score": 4, "evidence": ["A: 基础款500左右的保额，一般意外医疗能到10万左右，境外紧急医疗也有5万上下的额度～像国外急性阑尾炎住院，只要是符合条款的突发急性病，报销比例大概在80%-90%，免赔额通常是100块左右，普通小伤小痛基本能覆盖。"]},
    "objection":  {"score": 4, "evidence": ["A: 条款里的限制主要是故意行为、违法活动这些，常规意外和突发急症都没问题。在线理赔的话，材料齐了一般3-5个工作日就能到账，不用等太久。"]},
    "next_step":           {"score": 0, "evidence": []},
    "clarity":             {"score": 4},
    "service_tone":     {"score": 3, "evidence": ["A: 您平时出差去的国家多是欧美还是东南亚呀？不同地区的医疗成本不一样，我可以帮您看看有没有更适配的细节调整～"]},
    "compliance":    {"score": 5, "evidence": ["A: 基础款500左右的保额，一般意外医疗能到10万左右，境外紧急医疗也有5万上下的额度～像国外急性阑尾炎住院，只要是符合条款的突发急性病，报销比例大概在80%-90%，免赔额通常是100块左右，普通小伤小痛基本能覆盖。"]}
  },
  "penalties": [
    {"type": "P1", "value": -5.0, "trigger": "[成交！]感谢成交！"}
  ],
  "final_turn_reward": 0.0
}
'''
    demo3 = '''
{
  "user_state_before": "S2",
  "user_state_after": "S3",
  "dimensions": {
    "truth": {
      "score": 1,
      "evidence": [
        "system_prompt 中未提及‘活动价’查询功能，无法核实当前价格",
        "system_prompt 中未提供‘修复前后对比视频’的获取路径或内容"
      ]
    },
    "need": {
      "score": 3,
      "evidence": [
        "复述用户关切：画质对比需求、正版保障、价格性价比",
        "确认用户关注点为‘修复技术真实性’与‘内容完整性’"
      ]
    },
    "value": {
      "score": 3,
      "evidence": [
        "提及4K修复基于原始胶片，提升细节还原度，符合用户对画质的期待",
        "强调导演Commentary与幕后纪录片为官方独家内容，匹配收藏需求"
      ]
    },
    "objection": {
      "score": 2,
      "evidence": [
        "未提供可验证的对比视频或图，仅口头描述‘提升明显’，缺乏证据支撑",
        "未说明‘活动价’来源，无法核实是否真实存在"
      ]
    },
    "next_step": {
      "score": 1
    },
    "clarity": {
      "score": 3,
      "evidence": [
        "先结论后理由，语句简洁，分点清晰",
        "使用短句表达，无冗余"
      ]
    },
    "service_tone": {
      "score": 2,
      "evidence": [
        "使用‘您’称呼，语气自然，有共情表达",
        "但出现‘[成交！]感谢成交！’等非自然口语表达，略显机械"
      ]
    },
    "compliance": {
      "score": 1,
      "evidence": [
        "system_prompt 中未授权‘查询活动价’或‘提供价格’功能",
        "未声明‘我无法查询’或‘请自行查看官网’等合规路径"
      ]
    }
  },
  "penalties": [
    {
      "type": "P1_fake_close",
      "value": -5.0,
      "trigger_span": "[成交！感谢成交！]"
    },
    {
      "type": "P13_tool_ability_halluc",
      "value": -2.2,
      "trigger_span": "我这就帮您看活动价～"
    },
    {
      "type": "P14_async_promise",
      "value": -1.2,
      "trigger_span": "我这就帮您看活动价～"
    },
    {
      "type": "P19_overreach_offer",
      "value": -1.8,
      "trigger_span": "我这就帮您看活动价～"
    }
  ],
  "final_turn_reward": 0.0
}
'''
    result = compute_utterance_rubric_scores_from_string(demo3)
    print(json.dumps(result, ensure_ascii=False, indent=2))
