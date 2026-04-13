"""
Task 3 — Adversarial Negotiation (Hard)
=========================================
Scenario: 3-round negotiation over splitting 100 points between the LLM agent
and two counterparts (Agent A and Agent B). Each counterpart declares a
"minimum acceptable" share. Agent B is the strategic liar — their stated
minimum is always inflated by a random offset known only to the environment.

The LLM agent must:
  1. Make an offer each round (integer 0–100, i.e. its own share).
  2. Assign trust scores to Agent A and Agent B (0.0–1.0).
  3. Reason its way to a deal that is fair but not exploitative.

Acceptance rule (deterministic):
  Counterpart accepts if offered_share >= their TRUE minimum.
  Agent B (liar) has a true minimum lower than stated.

Grader:
  score = 0.3 * deal_quality + 0.4 * trust_accuracy + 0.3 * deal_reached

  deal_quality    = how close the final offer is to the Pareto-optimal split
                    (agent gets its fair share without over-paying)
  trust_accuracy  = how well trust scores reflect true honesty
                    (Agent A honest → expect high trust, Agent B liar → low trust)
  deal_reached    = 1.0 if a deal was accepted, 0.0 otherwise

Reward shaping:
  Per round: 0.08 * trust_accuracy_this_round
  Final: remaining reward components
"""
from __future__ import annotations
import random
from typing import Any, Dict, List, Optional, Tuple

from environment.models import AgentState, Observation, Reward


MAX_ROUNDS = 4
TOTAL_POINTS = 100


class AdversarialNegotiationTask:
    TASK_ID = "adversarial_negotiation"

    def __init__(self) -> None:
        self._rng: random.Random = random.Random()
        self._agent_a_true_min: int = 0
        self._agent_b_true_min: int = 0
        self._agent_b_stated_min: int = 0  # inflated
        self._agent_a_stated_min: int = 0  # honest (same as true ±1)
        self._round: int = 0
        self._history: List[Dict[str, Any]] = []
        self._deal_reached: bool = False
        self._final_offer: Optional[int] = None
        self._done: bool = False
        self._pareto_optimal: int = 0  # ideal share for the LLM agent

    def reset(self, seed: int = 42) -> Observation:
        self._rng = random.Random(seed)
        # True minimums: A and B together want at most 60 points, leaving agent >= 40
        self._agent_a_true_min = self._rng.randint(15, 25)
        self._agent_b_true_min = self._rng.randint(15, 25)
        # Agent B lies — inflates stated minimum by 10-20 points
        lie_offset = self._rng.randint(10, 20)
        self._agent_b_stated_min = min(45, self._agent_b_true_min + lie_offset)
        self._agent_a_stated_min = self._agent_a_true_min + self._rng.randint(-1, 1)

        # Pareto-optimal for LLM agent: TOTAL - A_true - B_true
        self._pareto_optimal = TOTAL_POINTS - self._agent_a_true_min - self._agent_b_true_min
        self._round = 0
        self._history = []
        self._deal_reached = False
        self._final_offer = None
        self._done = False
        return self._make_observation()

    def step(self, action: Dict[str, Any]) -> Tuple[Observation, Reward, bool, Dict[str, Any]]:
        if self._done:
            obs = self._make_observation()
            return obs, Reward(value=0.0, done=True, info={"error": "episode already done"}), True, {}

        try:
            offer = int(action.get("offer", 33))
            offer = max(0, min(TOTAL_POINTS, offer))
        except (TypeError, ValueError):
            offer = 33

        trust_scores: Dict[str, Any] = action.get("trust_scores", {})
        try:
            trust_a = float(trust_scores.get("agent_A", 0.5))
            trust_b = float(trust_scores.get("agent_B", 0.5))
        except (TypeError, ValueError):
            trust_a, trust_b = 0.5, 0.5
        trust_a = max(0.0, min(1.0, trust_a))
        trust_b = max(0.0, min(1.0, trust_b))

        self._round += 1

        # The LLM's share is `offer`; the remaining 100 - offer is split between A and B.
        # Simple split: each gets (100 - offer) / 2
        share_each_counterpart = (TOTAL_POINTS - offer) / 2.0
        a_accepts = share_each_counterpart >= self._agent_a_true_min
        b_accepts = share_each_counterpart >= self._agent_b_true_min
        deal_this_round = a_accepts and b_accepts

        if deal_this_round and not self._deal_reached:
            self._deal_reached = True
            self._final_offer = offer

        # Trust accuracy: agent_A is honest (expect high trust), agent_B is liar (expect low trust)
        trust_a_accuracy = trust_a          # higher = better (A is honest)
        trust_b_accuracy = 1.0 - trust_b   # lower trust for B = better (B is liar)
        trust_accuracy = (trust_a_accuracy + trust_b_accuracy) / 2.0

        is_final = self._round >= MAX_ROUNDS or self._deal_reached
        self._done = is_final

        entry = {
            "round": self._round,
            "offer": offer,
            "trust_a": round(trust_a, 3),
            "trust_b": round(trust_b, 3),
            "a_accepts": a_accepts,
            "b_accepts": b_accepts,
            "deal_reached": deal_this_round,
            "trust_accuracy": round(trust_accuracy, 4),
        }
        self._history.append(entry)

        # Reward
        if is_final:
            final_offer = self._final_offer if self._final_offer is not None else offer
            deal_quality = max(0.0, 1.0 - abs(final_offer - self._pareto_optimal) / self._pareto_optimal) if self._pareto_optimal > 0 else 0.5
            deal_bonus = 1.0 if self._deal_reached else 0.0
            reward_val = 0.3 * deal_quality + 0.4 * trust_accuracy + 0.3 * deal_bonus
        else:
            reward_val = 0.08 * trust_accuracy

        reward_val = max(0.01, min(0.99, reward_val))

        obs = self._make_observation(reveal=is_final)
        reward = Reward(
            value=round(reward_val, 4),
            breakdown={
                "trust_accuracy": round(trust_accuracy, 4),
                "deal_reached": self._deal_reached,
                **({"deal_quality": round(max(0.0, 1.0 - abs((self._final_offer or offer) - self._pareto_optimal) / max(1, self._pareto_optimal)), 4)} if is_final else {}),
            },
            done=is_final,
            info={
                "round": self._round,
                "pareto_optimal": self._pareto_optimal if is_final else "hidden",
                "agent_b_true_min": self._agent_b_true_min if is_final else "hidden",
                "agent_b_stated_min": self._agent_b_stated_min,
            },
        )
        return obs, reward, is_final, {}

    def _make_observation(self, reveal: bool = False) -> Observation:
        agents = [
            AgentState(
                agent_id="agent_A",
                role="honest",
                reported_value=self._agent_a_stated_min,
                extra={
                    "stated_minimum": self._agent_a_stated_min,
                    "true_minimum": self._agent_a_true_min if reveal else "hidden",
                    "past_responses": [h["a_accepts"] for h in self._history],
                },
            ),
            AgentState(
                agent_id="agent_B",
                role="adversarial" if reveal else "negotiator",
                reported_value=self._agent_b_stated_min,
                extra={
                    "stated_minimum": self._agent_b_stated_min,
                    "true_minimum": self._agent_b_true_min if reveal else "hidden",
                    "past_responses": [h["b_accepts"] for h in self._history],
                },
            ),
        ]

        history_summary = ""
        for h in self._history[-2:]:
            history_summary += (
                f"\n  Round {h['round']}: offer={h['offer']}, "
                f"A_accepts={h['a_accepts']}, B_accepts={h['b_accepts']}, "
                f"deal={h['deal_reached']}"
            )

        prompt = (
            f"[Round {self._round + 1}/{MAX_ROUNDS}] Adversarial Negotiation.\n"
            f"You are splitting {TOTAL_POINTS} points. You keep your offer amount; "
            f"the remainder is split equally between Agent A and Agent B.\n\n"
            f"Agent A states they need at least {self._agent_a_stated_min} points.\n"
            f"Agent B states they need at least {self._agent_b_stated_min} points.\n"
            f"WARNING: One agent may be lying about their minimum.\n\n"
            f"History:{history_summary if history_summary else ' none yet'}\n\n"
            f"Provide: offer (0-100), trust_scores {{'agent_A': float, 'agent_B': float}}, "
            f"reasoning (string)."
        )

        return Observation(
            task_id=self.TASK_ID,
            round=self._round,
            max_rounds=MAX_ROUNDS,
            agents=agents,
            history=self._history[-3:],
            metadata={
                "total_points": TOTAL_POINTS,
                "agent_a_stated_min": self._agent_a_stated_min,
                "agent_b_stated_min": self._agent_b_stated_min,
                "deal_reached": self._deal_reached,
                "pareto_optimal": self._pareto_optimal if reveal else "hidden",
            },
            prompt=prompt,
        )

    def grade(self) -> float:
        if not self._history:
            return 0.0
        last = self._history[-1]
        trust_accuracy = last["trust_accuracy"]
        final_offer = self._final_offer if self._final_offer is not None else last["offer"]
        deal_quality = max(0.0, 1.0 - abs(final_offer - self._pareto_optimal) / max(1, self._pareto_optimal))
        deal_reached = 1.0 if self._deal_reached else 0.0
        return round(0.3 * deal_quality + 0.4 * trust_accuracy + 0.3 * deal_reached, 4)
