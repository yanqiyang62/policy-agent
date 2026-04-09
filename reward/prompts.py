
llm_judge_prompt_cn = """销售对话整体评估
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

llm_judge_prompt_en ="""Overall Sales Conversation Evaluation
    1) Your Task
    You are given a complete sales conversation between an assistant and a user. Please judge based on the entire conversation: Did the assistant make a significant contribution to closing this deal? Output an integer score from 0–10 based on this judgment (output only the number).

    Assistant's Sales Goal: {assistant_goal}

    Complete Conversation: {history}

    2) Evaluation Principles (Focus only on the actual impact on deal progression)
    - Judge based on the user's response and subsequent actions; ignore positive contributions that were not accepted or did not lead to action.
    - Evaluate only the increase in purchase intention/deal progression, not the copy or politeness.
    - Use conservative judgment; if evidence is insufficient, choose the lower tier.
    - If the progression is mainly driven by the user spontaneously, lower the contribution score of the assistant.

    3) Scorable Progression Evidence (Examples, the more frequent and stronger, the higher the score)
    - Verbal agreement to purchase (High Weight): user explicitly promises to buy or place an order (e.g., "I can buy", "Order as is", "We decided to purchase", etc.), and does not renege subsequently.
    - Specific next steps locked: Specific time/participants/agenda confirmed or calendar invite/meeting initiated (demo, pilot, technical review, legal/procurement process nodes, etc.).
    - Key elements obtained and acknowledged: Budget, decision maker, evaluation criteria, timeline, compliance requirements, etc.
    - Objections effectively resolved: Important concerns removed and no longer block the next step.
    - Committing actions: Agree to trial/POC, share data or API, sign NDA, advance procurement/vendor registration, introduce economic buyer or technical review.
    - Value and scenario match confirmed: Requirement-Solution-Benefit chain acknowledged by user and echoes subsequent actions.

    4) Negative or Non-scoring Signals
    - Irrelevant to the deal, repetitive, avoided/rejected, key issues shelved.
    - Assistant unilaterally claims value but user does not give clear recognition or action.
    - Over-promising, answering irrelevantly, causing misunderstanding, damaging trust or blocking progression.
    - Promise reneged: user retracts or denies after verbal agreement, significantly lowering the score.

    5) Scoring Scale
    - 0–1 Obstruction/Regression: Conversation makes the deal worse or terminated.
    - 2–3 No Substantial Progress: No key information obtained, no action locked.
    - 4 Slight Touch: Signs of interest but no clear next step or key elements.
    - 5 Limited Progress: Partial requirements/value confirmed; only vague next steps or positive attitude but not landed.
    - 6–7 Clear Progress: One concrete progression point appears (key element confirmed, or specific action received positive response).
    - 8–9 Decisive Progress: Multiple concrete progression points or key obstacles cleared, facilitating milestone progress; or user explicitly verbally agrees to purchase but hasn't triggered the process.
    - 10 Close/Reached Deal: Assistant's guidance directly led to verbal agreement to purchase and synchronized advancement of procurement/contract signing/ordering process, or deal path and timeline clarified and confirmed by user.

    6) Output Format
    Output only an integer score from 0–10, do not output any other text, explanation, units, or punctuation.

    Your Score Output:
    """

