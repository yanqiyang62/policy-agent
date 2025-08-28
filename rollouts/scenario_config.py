"""Scenario configuration loader for rollout initialization.

This module provides classes to load conversation rollout scenarios from a JSONL
file. Each line in the JSONL file represents one scenario and includes:

- scenario_id: Unique identifier
- system_prompt: System role prompt text
- customer_persona: Dict with persona details (role required)
- triggers: Optional list of trigger rules (keyword or regex)
- trigger_utterances: Optional list of example utterances
- metadata: Optional extra metadata

Example JSONL line:
{
  "scenario_id": "onboarding_v1",
  "system_prompt": "You are a helpful assistant guiding new users.",
  "customer_persona": {"role": "first-time buyer", "tone": "friendly"},
  "triggers": [{"pattern": "onboard", "type": "keyword"}],
  "trigger_utterances": ["how do I start"],
  "metadata": {"lang": "en"}
}
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union


@dataclass
class TriggerRule:
    """Represents a trigger rule that activates a scenario based on user text."""

    pattern: str
    type: str = "keyword"  # 'keyword' or 'regex'
    tags: List[str] = field(default_factory=list)

    def matches(self, text: str) -> bool:
        """Return True if this trigger matches the provided text."""
        if self.type == "regex":
            try:
                return re.search(self.pattern, text) is not None
            except re.error:
                return False
        return self.pattern.lower() in text.lower()


@dataclass
class CustomerPersona:
    """Structured customer persona information."""

    role: str
    profile: Optional[str] = None
    goals: List[str] = field(default_factory=list)
    tone: Optional[str] = None
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ScenarioConfig:
    """Rollout scenario configuration."""

    scenario_id: str
    system_prompt: str
    customer_persona: CustomerPersona
    triggers: List[TriggerRule] = field(default_factory=list)
    trigger_utterances: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def match_triggers(self, text: str) -> List[TriggerRule]:
        """Return all trigger rules that match the provided text."""
        return [t for t in self.triggers if t.matches(text)]

    # Legacy single system messages method removed in favor of dual personas

    def to_dual_persona_system_messages(self) -> Dict[str, List[Dict[str, str]]]:
        """Build separated system messages for user-persona and assistant-persona.

        Returns a dict with keys:
          - 'system_messages_user': system messages emphasizing the customer persona
          - 'system_messages_assistant': system messages emphasizing the seller/assistant persona
        """
        # Base system prompt shown to both sides
        base_prompt = []
        if self.system_prompt:
            base_prompt.append({"role": "system", "content": self.system_prompt})

        # User/customer persona encoding
        user_bits: List[str] = [f"role: {self.customer_persona.role}"]
        if self.customer_persona.profile:
            user_bits.append(f"profile: {self.customer_persona.profile}")
        if self.customer_persona.goals:
            user_bits.append("goals: " + ", ".join(self.customer_persona.goals))
        if self.customer_persona.tone:
            user_bits.append(f"tone: {self.customer_persona.tone}")
        if self.customer_persona.extras:
            extras_pairs = ", ".join(
                f"{k}: {v}" for k, v in self.customer_persona.extras.items()
            )
            user_bits.append(f"extras: {extras_pairs}")
        user_msg = {
            "role": "system",
            "content": "Customer Persona - " + "; ".join(user_bits),
        }

        # Assistant/seller persona could be the same or provided via metadata at runtime
        # Here we prepare a placeholder that downstream can override/extend via scenario metadata.
        assistant_bits: List[str] = [
            "role: sales agent",
            "objective: promote product and close deal",
        ]
        assistant_msg = {
            "role": "system",
            "content": "Assistant Persona - " + "; ".join(assistant_bits),
        }

        return {
            "system_messages_user": base_prompt + [user_msg],
            "system_messages_assistant": base_prompt + [assistant_msg],
        }


class ScenarioConfigLoader:
    """
    Loads rollout scenario configurations from a JSONL file.

    Each line must be a JSON object with:
      - scenario_id: str
      - system_prompt: str
      - customer_persona: { role: str, profile?: str, goals?: [str], tone?: str, ... }
      - triggers?: [ { pattern: str, type?: 'keyword'|'regex', tags?: [str] }, ... ]
      - trigger_utterances?: [str, ...]
      - metadata?: { ... }
    """

    def __init__(self, jsonl_path: Union[str, Path]) -> None:
        self.jsonl_path = Path(jsonl_path)
        self._scenarios: Dict[str, ScenarioConfig] = {}
        self._loaded: bool = False

    def load(self) -> None:
        """Load the JSONL file once; re-entrant and idempotent."""
        if self._loaded:
            return
        if not self.jsonl_path.exists():
            raise FileNotFoundError(f"JSONL file not found: {self.jsonl_path}")

        with self.jsonl_path.open("r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"Invalid JSON on line {line_num}: {e}") from e

                scenario = self._parse_scenario(raw, line_num)
                if scenario.scenario_id in self._scenarios:
                    raise ValueError(
                        f"Duplicate scenario_id '{scenario.scenario_id}' on line {line_num}"
                    )
                self._scenarios[scenario.scenario_id] = scenario

        self._loaded = True

    def _parse_scenario(self, raw: Dict[str, Any], line_num: int) -> ScenarioConfig:
        """Validate and convert raw dict to ScenarioConfig."""
        for key in ("scenario_id", "system_prompt", "customer_persona"):
            if key not in raw:
                raise ValueError(f"Missing required field '{key}' on line {line_num}")

        persona_raw = raw["customer_persona"]
        if not isinstance(persona_raw, dict) or "role" not in persona_raw:
            raise ValueError(f"'customer_persona.role' is required on line {line_num}")

        persona = CustomerPersona(
            role=persona_raw["role"],
            profile=persona_raw.get("profile"),
            goals=list(persona_raw.get("goals", [])),
            tone=persona_raw.get("tone"),
            extras={
                k: v
                for k, v in persona_raw.items()
                if k not in {"role", "profile", "goals", "tone"}
            },
        )

        triggers_raw = raw.get("triggers", [])
        triggers: List[TriggerRule] = []
        for tr in triggers_raw:
            if not isinstance(tr, dict) or "pattern" not in tr:
                raise ValueError(f"Each trigger must have 'pattern' on line {line_num}")
            ttype = tr.get("type", "keyword")
            if ttype not in ("keyword", "regex"):
                raise ValueError(
                    f"Trigger 'type' must be 'keyword' or 'regex' on line {line_num}"
                )
            triggers.append(
                TriggerRule(
                    pattern=tr["pattern"],
                    type=ttype,
                    tags=list(tr.get("tags", [])),
                )
            )

        scenario = ScenarioConfig(
            scenario_id=str(raw["scenario_id"]),
            system_prompt=str(raw["system_prompt"]),
            customer_persona=persona,
            triggers=triggers,
            trigger_utterances=list(raw.get("trigger_utterances", [])),
            metadata=dict(raw.get("metadata", {})),
        )
        return scenario

    def get(self, scenario_id: str) -> ScenarioConfig:
        """Return a scenario by id, loading on first access."""
        self.load()
        if scenario_id not in self._scenarios:
            raise KeyError(f"Scenario '{scenario_id}' not found")
        return self._scenarios[scenario_id]

    def all(self) -> List[ScenarioConfig]:
        """Return all scenarios."""
        self.load()
        return list(self._scenarios.values())

    def match_any(self, text: str) -> List[ScenarioConfig]:
        """Return scenarios whose triggers match the provided text."""
        self.load()
        matched: List[ScenarioConfig] = []
        for scenario in self._scenarios.values():
            if scenario.match_triggers(text):
                matched.append(scenario)
        return matched

    def __len__(self) -> int:
        """Number of loaded scenarios."""
        self.load()
        return len(self._scenarios)

    def __iter__(self) -> Iterable[ScenarioConfig]:
        """Iterate through scenarios."""
        self.load()
        return iter(self._scenarios.values())
