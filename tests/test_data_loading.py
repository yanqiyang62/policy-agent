"""Tests for training data loading and reward propagation.

Covers:
- ScenarioConfigLoader JSONL parsing and system messages construction
- create_training_data loading from JSONL and attaching system messages
- create_training_batch reward propagation to first assistant replies
"""

import sys
from pathlib import Path

# Ensure project root is importable when running the test file directly
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import pytest
import torch

from rollouts import DialogueNode
from rollouts.scenario_config import ScenarioConfigLoader
from train_grpo import create_training_data
from training.data_utils import create_training_batch


def _write_jsonl(tmp_path: Path, name: str, lines: List[Dict[str, Any]]) -> Path:
    path = tmp_path / name
    with path.open("w", encoding="utf-8") as f:
        for obj in lines:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    return path


def test_scenario_loader_parses_jsonl_and_system_messages(tmp_path: Path) -> None:
    """Verify ScenarioConfigLoader parses JSONL and builds system messages."""
    lines = [
        {
            "scenario_id": "onboarding_v1",
            "system_prompt": "You are a helpful assistant guiding new users.",
            "customer_persona": {"role": "first-time buyer", "tone": "friendly"},
            "triggers": [{"pattern": "onboard", "type": "keyword"}],
            "trigger_utterances": ["how do I start"],
            "metadata": {"lang": "en"},
        },
        {
            "scenario_id": "refund_v1",
            "system_prompt": "You help users with refund questions.",
            "customer_persona": {"role": "refund seeker", "tone": "calm"},
            "triggers": [{"pattern": "refund", "type": "keyword"}],
            "trigger_utterances": ["I need a refund"],
            "metadata": {"lang": "en"},
        },
    ]
    jsonl_path = _write_jsonl(tmp_path, "scenarios.jsonl", lines)

    loader = ScenarioConfigLoader(jsonl_path)
    scenarios = loader.all()

    assert len(scenarios) == 2
    s0 = scenarios[0]
    dual = s0.to_dual_persona_system_messages()
    assert isinstance(dual.get("system_messages_assistant"), list)
    assert isinstance(dual.get("system_messages_user"), list)
    assert s0.triggers and s0.trigger_utterances


def test_create_training_data_from_jsonl_attaches_system_messages(
    tmp_path: Path,
) -> None:
    """create_training_data should produce root nodes with system messages in metadata."""
    lines = [
        {
            "scenario_id": "s1",
            "system_prompt": "Sys1",
            "customer_persona": {"role": "role1"},
            "triggers": [{"pattern": "hello", "type": "keyword"}],
            "trigger_utterances": ["hello"],
        },
        {
            "scenario_id": "s2",
            "system_prompt": "Sys2",
            "customer_persona": {"role": "role2"},
            "triggers": [{"pattern": "start", "type": "keyword"}],
            "trigger_utterances": ["start"],
        },
    ]
    jsonl_path = _write_jsonl(tmp_path, "scenarios.jsonl", lines)

    args = SimpleNamespace(scenarios_jsonl=str(jsonl_path), scenario_filter=None)
    roots = create_training_data(args)

    assert len(roots) == 2
    for root in roots:
        assert isinstance(root, DialogueNode)
        # New dual personas should exist
        assert isinstance(root.metadata.get("system_messages_assistant"), list)
        assert isinstance(root.metadata.get("system_messages_user"), list)
        # Ensure conversation history begins with assistant system messages when requested
        history_assist = root.get_conversation_history(
            system_messages_key="system_messages_assistant"
        )
        assert history_assist[0]["role"] == "system"
        assert history_assist[-1]["role"] == "user"

        # Ensure conversation history begins with user system messages when requested
        history_user = root.get_conversation_history(
            system_messages_key="system_messages_user"
        )
        assert history_user[0]["role"] == "system"
        assert history_user[-1]["role"] == "user"


class _MockRollout:
    """Minimal rollout stub that returns a prepared tree."""

    def __init__(self, root: DialogueNode, histories: List[List[Dict[str, str]]]):
        self._root = root
        self._histories = histories

    def rollout(
        self, root_node: DialogueNode, num_turns: int = 1, **kwargs: Any
    ) -> Tuple[DialogueNode, List[List[Dict[str, str]]]]:
        return self._root, self._histories


def test_create_training_batch_uses_propagated_reward(tmp_path: Path) -> None:
    """First assistant reply sample should carry propagated reward from leaf nodes."""
    # Build conversation tree: user -> assistant -> leaf
    root = DialogueNode(message="hi", role="user", metadata={})
    first_assistant = DialogueNode(
        message="assistant reply", role="assistant", metadata={}
    )
    first_assistant.logprobs = torch.randn(5)  # mock old logprobs for assistant reply
    root.add_child(first_assistant)

    # Leaf under assistant; encode a keyword for reward UDF
    leaf = DialogueNode(message="GOOD leaf", role="user", metadata={})
    first_assistant.add_child(leaf)

    # Histories (not used by create_training_batch logic directly)
    histories = [root.get_conversation_history()]

    # Mock rollout returning the prepared root
    rollout = _MockRollout(root, histories)

    # Reward UDF: reward 2.0 if message contains 'GOOD', else 0.0
    def reward_fn(node: DialogueNode, history: List[Dict[str, str]]) -> float:
        return 2.0 if "GOOD" in (node.message or "") else 0.0

    batch = create_training_batch(
        rollout=rollout,  # type: ignore[arg-type]
        root_nodes=[root],
        num_turns=1,
        responses_per_turn=1,
        reward_function=reward_fn,
    )

    assert len(batch) == 1
    item = batch[0]
    # Response should be the first assistant reply
    assert item["response"] == "assistant reply"
    # Reward should be propagated from leaf (2.0)
    assert pytest.approx(item["reward"], rel=1e-6) == 2.0
    # Old logprobs come from the assistant node
    assert isinstance(item.get("old_logprobs"), torch.Tensor)
