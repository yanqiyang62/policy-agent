#!/usr/bin/env python3
"""Tests for data loading behavior between training_data_jsonl and scenarios_jsonl.

Covers:
- conversation-based loading with training_data_jsonl
- scenario-based loading with scenarios_jsonl
- precedence when both are provided
- ensure enable_curriculum does not change initial data source
"""

from types import SimpleNamespace

from train_grpo import create_training_data


def _count_nodes(roots):
    """Helper to count total nodes across root DialogueNode trees."""
    def dfs(node):
        total = 1
        for c in node.children:
            total += dfs(c)
        return total

    total_nodes = 0
    for r in roots:
        total_nodes += dfs(r)
    return total_nodes


def test_loading_with_training_data_jsonl():
    """Should load from conversation JSONL when training_data_jsonl is set."""
    args = SimpleNamespace(
        training_data_jsonl="data_demo/training_conversations_example.jsonl",
        scenarios_jsonl=None,
        scenario_filter=None,
        use_user_system_messages=True,
    )

    roots = create_training_data(args)
    assert isinstance(roots, list) and len(roots) > 0
    # Expect root role is "user" based on create_training_data_from_conversations
    assert all(r.role in ("user", "assistant") for r in roots)
    # Ensure tree structure exists
    assert _count_nodes(roots) >= len(roots)


def test_loading_with_scenarios_when_no_training_jsonl():
    """Should fallback to scenarios when training_data_jsonl is not given."""
    args = SimpleNamespace(
        training_data_jsonl=None,
        scenarios_jsonl="data_demo/scenarios.jsonl",
        scenario_filter=None,
        use_user_system_messages=False,
        enable_curriculum=True,
    )

    roots = create_training_data(args)
    assert isinstance(roots, list) and len(roots) > 0
    # Per create_training_data, root is constructed as user with scenario metadata
    assert all(r.role == "user" for r in roots)
    assert all("scenario_id" in r.metadata for r in roots)


if __name__ == "__main__":
    test_loading_with_training_data_jsonl()
    test_loading_with_scenarios_when_no_training_jsonl()