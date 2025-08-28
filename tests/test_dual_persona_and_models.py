"""Tests for dual persona system messages and model selection in rollout.

Run with:
  pytest -q -k dual_persona_and_models

Set breakpoints inside rollout to debug expansion/model selection.
"""

from typing import Any, Dict, List, Optional, Tuple

import torch

from rollouts import BeamSearchRollout, DialogueNode
from rollouts.base import MaxDepthTermination


class MockModel:
    """Simple mock model that records last conversation history and call count."""

    def __init__(self, name: str):
        self.name = name
        self.call_count = 0
        self.last_history: Optional[List[Dict[str, str]]] = None

    def generate_response(
        self,
        conversation_history: List[Dict[str, str]],
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        **kwargs: Any,
    ) -> Tuple[str, Optional[torch.Tensor]]:
        self.call_count += 1
        # record the last conversation history for assertions
        # make a shallow copy to avoid mutation surprises
        self.last_history = list(conversation_history)
        text = f"[{self.name}] reply {self.call_count}"
        return text, None


def _contains_system(history: Optional[List[Dict[str, str]]], marker: str) -> bool:
    if not history:
        return False
    return any(
        turn.get("role") == "system" and marker in (turn.get("content") or "")
        for turn in history
    )


def test_dual_persona_and_models():
    # Prepare mock models
    policy = MockModel(name="policy_model")
    actor = MockModel(name="actor_model")

    # Root metadata includes dual personas
    metadata = {
        "system_messages_assistant": [
            {
                "role": "system",
                "content": "ASSISTANT_SP: promote product and close deal",
            }
        ],
        "system_messages_user": [
            {"role": "system", "content": "USER_SP: customer persona and goals"}
        ],
        # keep generic for backward compatibility
        "system_messages": [
            {"role": "system", "content": "GENERIC_SP: default system prompt"}
        ],
    }

    # Create root node (user starts)
    root = DialogueNode(message="Trigger", role="user", metadata=metadata)

    # Rollout with max depth condition
    rollout = BeamSearchRollout(
        policy_model=policy,
        actor_model=actor,
        termination_conditions=[MaxDepthTermination(max_depth=4)],
        beam_width=2,
    )

    # Execute rollout for two turns
    updated_root, histories = rollout.rollout(
        root_node=root,
        num_turns=2,
        responses_per_turn=1,
    )

    # Assertions: tree expanded
    assert updated_root is root
    assert len(root.children) >= 1

    # First expansion: next role is assistant → should use policy model
    first_child = root.children[0]
    assert first_child.role == "assistant"
    assert first_child.model_name == policy.name
    # The policy model saw assistant persona system prompt
    assert _contains_system(policy.last_history, "ASSISTANT_SP")

    # Second expansion from assistant node: next role is user → should use actor model
    # Depending on beam selection, expansion may proceed on the same child
    # Locate any grandchild at depth 2
    grandchildren = []
    for c in root.children:
        grandchildren.extend(c.children)
    assert grandchildren, "Expected a second-turn expansion to produce grandchildren"
    # The actor model should have been called and seen the user persona system prompt
    assert actor.call_count >= 1
    assert _contains_system(actor.last_history, "USER_SP")


if __name__ == "__main__":
    test_dual_persona_and_models()
