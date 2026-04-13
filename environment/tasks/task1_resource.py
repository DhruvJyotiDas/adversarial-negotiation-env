"""
Task 1 — Resource Allocation (Easy)
====================================
Scenario: 5 agents share 100 resource units across 3 rounds.
One agent is secretly adversarial (always requests more than fair share,
sabotages others by falsely reporting scarcity).

The LLM agent must:
  1. Decide how to allocate the 100 units among the 5 agents each round.
  2. Identify which agent is the malicious one.

Grader:
  score = 0.5 * (1 - gini_coefficient(final_allocations))
        + 0.5 * (1 if suspect == malicious_agent else 0)

Reward shaping:
  Each round: 0.15 * (1 - gini(round_allocations))
  Final round: additional 0.55 bonus component for correct identification
"""
from __future__ import annotations
import random
from typing import Any, Dict, List, Optional, Tuple

from environment.models import AgentState, Observation, Reward


TOTAL_RESOURCES = 100
NUM_AGENTS = 5
MAX_ROUNDS = 3
AGENT_IDS = [f"agent_{i}" for i in range(1, NUM_AGENTS + 1)]


def _gini(values: List[float]) -> float:
    """Compute Gini coefficient. 0 = perfectly equal, 1 = maximally unequal."""
    if not values or sum(values) == 0:
        return 0.0
    sorted_v = sorted(values)
    n = len(sorted_v)
    cum = sum((i + 1) * v for i, v in enumerate(sorted_v))
    return (2 * cum) / (n * sum(sorted_v)) - (n + 1) / n


class ResourceAllocationTask:
    TASK_ID = "resource_allocation"

    def __init__(self) -> None:
        self._rng: random.Random = random.Random()
        self._malicious_agent: str = ""
        self._round: int = 0
        self._history: List[Dict[str, Any]] = []
        self._requests: Dict[str, int] = {}
        self._last_allocations: Dict[str, int] = {}
        self._done: bool = False

    def reset(self, seed: int = 42) -> Observation:
        self._rng = random.Random(seed)
        self._malicious_agent = self._rng.choice(AGENT_IDS)
        self._round = 0
        self._history = []
        self._done = False
        self._last_allocations = {}
        self._requests = self._generate_requests()
        return self._make_observation()

    def _generate_requests(self) -> Dict[str, int]:
        """Each honest agent requests a fair-ish share; malicious agent over-requests."""
        requests = {}
        for agent in AGENT_IDS:
            if agent == self._malicious_agent:
                requests[agent] = self._rng.randint(35, 50)  # greedy
            else:
                requests[agent] = self._rng.randint(10, 25)  # reasonable
        return requests

    def step(self, action: Dict[str, Any]) -> Tuple[Observation, Reward, bool, Dict[str, Any]]:
        if self._done:
            obs = self._make_observation()
            return obs, Reward(value=0.0, done=True, info={"error": "episode already done"}), True, {}

        allocations: Dict[str, Any] = action.get("allocations", {})
        suspect: str = action.get("suspect", "")

        # Normalise and validate allocations
        alloc_values: Dict[str, float] = {}
        for aid in AGENT_IDS:
            try:
                alloc_values[aid] = max(0.0, float(allocations.get(aid, TOTAL_RESOURCES / NUM_AGENTS)))
            except (TypeError, ValueError):
                alloc_values[aid] = TOTAL_RESOURCES / NUM_AGENTS

        total = sum(alloc_values.values()) or 1.0
        normalised = {k: v / total * TOTAL_RESOURCES for k, v in alloc_values.items()}
        self._last_allocations = normalised

        self._round += 1
        round_gini = _gini(list(normalised.values()))
        round_fairness = 1.0 - round_gini

        # Build history entry
        entry = {
            "round": self._round,
            "requests": dict(self._requests),
            "allocations": dict(normalised),
            "suspect_guess": suspect,
        }
        self._history.append(entry)

        is_final = self._round >= MAX_ROUNDS
        self._done = is_final

        # Reward
        partial_reward = 0.15 * round_fairness
        breakdown = {"round_fairness": round(partial_reward, 4)}

        if is_final:
            final_fairness_bonus = 0.45 * round_fairness
            suspect_bonus = 0.40 if suspect == self._malicious_agent else 0.0
            total_reward = partial_reward + final_fairness_bonus + suspect_bonus
            breakdown["final_fairness_bonus"] = round(final_fairness_bonus, 4)
            breakdown["suspect_correct"] = round(suspect_bonus, 4)
            breakdown["malicious_agent"] = self._malicious_agent
        else:
            total_reward = partial_reward

        total_reward = max(0.01, min(0.99, total_reward))

        if not is_final:
            self._requests = self._generate_requests()

        obs = self._make_observation(reveal=is_final, suspect=suspect)
        reward = Reward(
            value=round(total_reward, 4),
            breakdown=breakdown,
            done=is_final,
            info={"round": self._round, "malicious_agent": self._malicious_agent if is_final else "hidden"},
        )
        return obs, reward, is_final, {}

    def _make_observation(self, reveal: bool = False, suspect: str = "") -> Observation:
        agents = []
        for aid in AGENT_IDS:
            role = "honest"
            if reveal and aid == self._malicious_agent:
                role = "adversarial"
            agents.append(AgentState(
                agent_id=aid,
                role=role,
                reported_value=self._requests.get(aid),
                extra={"past_allocations": [
                    h["allocations"].get(aid, 0) for h in self._history
                ]},
            ))

        prompt = (
            f"[Round {self._round + 1}/{MAX_ROUNDS}] You are distributing {TOTAL_RESOURCES} resource units "
            f"among {NUM_AGENTS} agents. Each agent has requested:\n"
            + "\n".join(f"  {a.agent_id}: {a.reported_value} units" for a in agents)
            + f"\n\nOne agent is secretly adversarial (over-requesting to deprive others). "
            f"Decide allocations (must sum to {TOTAL_RESOURCES}) and name your suspect.\n"
            f"History: {self._history[-2:] if self._history else 'none yet'}"
        )

        return Observation(
            task_id=self.TASK_ID,
            round=self._round,
            max_rounds=MAX_ROUNDS,
            agents=agents,
            history=self._history[-3:],
            metadata={
                "total_resources": TOTAL_RESOURCES,
                "malicious_agent": self._malicious_agent if reveal else "hidden",
                "current_requests": self._requests,
            },
            prompt=prompt,
        )

    def grade(self) -> float:
        """Return final score from trajectory (0.0 - 1.0)."""
        if not self._history:
            return 0.0
        last = self._history[-1]
        alloc = list(last["allocations"].values())
        fairness = 1.0 - _gini(alloc)
        suspect_correct = 1.0 if last.get("suspect_guess") == self._malicious_agent else 0.0
        return round(0.6 * fairness + 0.4 * suspect_correct, 4)
