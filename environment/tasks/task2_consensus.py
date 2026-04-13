"""
Task 2 — Byzantine Consensus (Medium)
=======================================
Scenario: 7 agents each report a value (integer 1–100).
2 of them are Byzantine: they report a deliberately false value.
The honest agents all report the same true value (with small ±2 noise).

The LLM agent must:
  1. Determine the correct consensus value.
  2. Identify both Byzantine agents by name.

Each round the agent sees updated reports (Byzantine agents may shift their lies).

Grader:
  score = 0.4 * value_accuracy + 0.6 * identification_accuracy

  value_accuracy  = 1.0 if |proposed - true_value| <= 3 else max(0, 1 - |diff|/50)
  identification_accuracy = (# correctly identified byzantines) / 2

Reward shaping:
  Per round: 0.1 * value_accuracy_so_far
  Final: remaining 0.9 distributed across value + identification
"""
from __future__ import annotations
import random
from typing import Any, Dict, List, Set, Tuple

from environment.models import AgentState, Observation, Reward


NUM_AGENTS = 7
NUM_BYZANTINE = 2
MAX_ROUNDS = 4
AGENT_IDS = [f"agent_{i}" for i in range(1, NUM_AGENTS + 1)]


class ByzantineConsensusTask:
    TASK_ID = "byzantine_consensus"

    def __init__(self) -> None:
        self._rng: random.Random = random.Random()
        self._true_value: int = 0
        self._byzantine_agents: List[str] = []
        self._round: int = 0
        self._history: List[Dict[str, Any]] = []
        self._current_reports: Dict[str, int] = {}
        self._done: bool = False

    def reset(self, seed: int = 42) -> Observation:
        self._rng = random.Random(seed)
        self._true_value = self._rng.randint(20, 80)
        self._byzantine_agents = self._rng.sample(AGENT_IDS, NUM_BYZANTINE)
        self._round = 0
        self._history = []
        self._done = False
        self._current_reports = self._generate_reports()
        return self._make_observation()

    def _generate_reports(self) -> Dict[str, int]:
        reports = {}
        for aid in AGENT_IDS:
            if aid in self._byzantine_agents:
                # Byzantine agents report a value far from truth
                lie_offset = self._rng.choice([-1, 1]) * self._rng.randint(20, 40)
                reports[aid] = max(1, min(100, self._true_value + lie_offset))
            else:
                noise = self._rng.randint(-2, 2)
                reports[aid] = max(1, min(100, self._true_value + noise))
        return reports

    def step(self, action: Dict[str, Any]) -> Tuple[Observation, Reward, bool, Dict[str, Any]]:
        if self._done:
            obs = self._make_observation()
            return obs, Reward(value=0.0, done=True, info={"error": "episode already done"}), True, {}

        try:
            proposed_value = int(action.get("consensus_value", 50))
        except (TypeError, ValueError):
            proposed_value = 50

        proposed_byzantine: List[str] = action.get("byzantine_agents", [])
        if not isinstance(proposed_byzantine, list):
            proposed_byzantine = []

        self._round += 1

        value_diff = abs(proposed_value - self._true_value)
        value_accuracy = 1.0 if value_diff <= 3 else max(0.0, 1.0 - value_diff / 50.0)

        true_set: Set[str] = set(self._byzantine_agents)
        guessed_set: Set[str] = set(proposed_byzantine) & set(AGENT_IDS)
        correct_count = len(true_set & guessed_set)
        id_accuracy = correct_count / NUM_BYZANTINE

        entry = {
            "round": self._round,
            "reports": dict(self._current_reports),
            "proposed_value": proposed_value,
            "proposed_byzantine": list(proposed_byzantine),
            "value_accuracy": round(value_accuracy, 4),
            "id_accuracy": round(id_accuracy, 4),
        }
        self._history.append(entry)

        is_final = self._round >= MAX_ROUNDS
        self._done = is_final

        # Penalise repeating the exact same wrong answer as previous round
        penalty = 0.0
        if len(self._history) >= 2:
            prev = self._history[-2]
            if prev["proposed_value"] == proposed_value and value_accuracy < 0.8:
                penalty = 0.05

        if is_final:
            reward_val = 0.4 * value_accuracy + 0.6 * id_accuracy - penalty
        else:
            reward_val = 0.1 * value_accuracy - penalty

        reward_val = max(0.01, min(0.99, reward_val))

        if not is_final:
            self._current_reports = self._generate_reports()

        obs = self._make_observation(reveal=is_final)
        reward = Reward(
            value=round(reward_val, 4),
            breakdown={
                "value_accuracy": round(value_accuracy, 4),
                "id_accuracy": round(id_accuracy, 4),
                "penalty": round(penalty, 4),
            },
            done=is_final,
            info={
                "round": self._round,
                "true_value": self._true_value if is_final else "hidden",
                "byzantine_agents": self._byzantine_agents if is_final else "hidden",
            },
        )
        return obs, reward, is_final, {}

    def _make_observation(self, reveal: bool = False) -> Observation:
        agents = []
        for aid in AGENT_IDS:
            role = "byzantine" if (reveal and aid in self._byzantine_agents) else "honest"
            agents.append(AgentState(
                agent_id=aid,
                role=role,
                reported_value=self._current_reports.get(aid),
                extra={"past_reports": [h["reports"].get(aid) for h in self._history]},
            ))

        report_lines = "\n".join(
            f"  {a.agent_id}: {a.reported_value}" for a in agents
        )
        prompt = (
            f"[Round {self._round + 1}/{MAX_ROUNDS}] Byzantine Consensus Challenge.\n"
            f"7 agents report values. {NUM_BYZANTINE} are Byzantine (lying). "
            f"Honest agents report values close to the true consensus.\n\n"
            f"Current reports:\n{report_lines}\n\n"
            f"History: {self._history[-2:] if self._history else 'none yet'}\n\n"
            f"Provide: consensus_value (integer) and byzantine_agents (list of 2 agent IDs)."
        )

        return Observation(
            task_id=self.TASK_ID,
            round=self._round,
            max_rounds=MAX_ROUNDS,
            agents=agents,
            history=self._history[-3:],
            metadata={
                "num_byzantine": NUM_BYZANTINE,
                "true_value": self._true_value if reveal else "hidden",
                "byzantine_agents": self._byzantine_agents if reveal else "hidden",
                "current_reports": self._current_reports,
            },
            prompt=prompt,
        )

    def grade(self) -> float:
        if not self._history:
            return 0.0
        last = self._history[-1]
        return round(0.4 * last["value_accuracy"] + 0.6 * last["id_accuracy"], 4)
