"""
采样脚本：将对话源文件转换为 RL 训练格式。

采样规则（从 sales_dual_dialog_2k.jsonl -> sales_dual_dialog_6k_rl_train.jsonl 逆向得出）：
1. 对于每条包含 N 条 messages 的对话，采样数量 = (N - 5) // 5 + 1（最少1条）
2. 从所有偶数索引 [0, 2, 4, ..., N-2] 中随机选取 num_samples 个截断点
3. 每个截断点生成一条训练样本，conversation_history = messages[0:cutoff+1]，最后一条为 user
4. 输出格式包含 conversation_history, system_messages_user, system_messages_assistant, metadata
"""

import json
import random
import sys
import os

random.seed(42)


def compute_num_samples(num_messages):
    """根据对话长度计算采样数量"""
    if num_messages < 2:
        return 0
    return max(1, (num_messages - 5) // 5 + 1)


def sample_conversation(conv):
    """对单条对话进行采样，生成多条 RL 训练数据"""
    messages = conv["messages"]
    num_msgs = len(messages)

    # 所有可能的偶数截断点（确保最后一条是 user）
    possible_cutoffs = [i for i in range(0, num_msgs, 2)]

    num_samples = compute_num_samples(num_msgs)
    if num_samples == 0:
        return []

    # 随机选取截断点
    selected_cutoffs = random.sample(possible_cutoffs, min(num_samples, len(possible_cutoffs)))

    results = []
    for cutoff in selected_cutoffs:
        conversation_history = messages[: cutoff + 1]

        sample = {
            "conversation_history": conversation_history,
            "system_messages_user": [
                {"role": "system", "content": conv["user_system_prompt"]}
            ],
            "system_messages_assistant": [
                {"role": "system", "content": conv["assistant_system_prompt"]}
            ],
            "metadata": {
                "scenario_id": f"{conv['id']}_{cutoff}",
                "scenario": conv["scenario"]["scenario"],
                "from": "dual_simulator",
            },
        }
        results.append(sample)

    return results


def main():
    if len(sys.argv) < 2:
        print("Usage: python sample_rl_train.py <input_file> [output_file]")
        sys.exit(1)

    input_file = sys.argv[1]
    if len(sys.argv) >= 3:
        output_file = sys.argv[2]
    else:
        # 自动生成输出文件名
        base = os.path.splitext(os.path.basename(input_file))[0]
        output_file = f"{base}_rl_train.jsonl"

    total_convs = 0
    total_samples = 0

    with open(input_file, "r", encoding="utf-8") as fin, open(
        output_file, "w", encoding="utf-8"
    ) as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            conv = json.loads(line)
            samples = sample_conversation(conv)
            for s in samples:
                fout.write(json.dumps(s, ensure_ascii=False) + "\n")
            total_convs += 1
            total_samples += len(samples)

    print(f"Input: {input_file}")
    print(f"Output: {output_file}")
    print(f"Conversations: {total_convs}")
    print(f"Training samples: {total_samples}")


if __name__ == "__main__":
    main()
