"""
Core OpenEnv environment dispatcher.
Implements the standard step() / reset() / state() interface.
"""
from __future__ import annotations
from typing import Any, Dict, Optional, Tuple

from environment.models import Action, Observation, Reward
from environment.tasks import TASK_REGISTRY


class AdversarialNegotiationEnv:
    """
    OpenEnv-compliant environment for adversarial multi-agent negotiation tasks.

    Supported tasks:
      - resource_allocation   (easy)
      - byzantine_consensus   (medium)
      - adversarial_negotiation (hard)
    """

    def __init__(self) -> None:
        self._task: Optional[Any] = None
        self._task_id: str = ""
        self._seed: int = 42
        self._step_count: int = 0
        self._current_obs: Optional[Observation] = None
        self._done: bool = True

    # ------------------------------------------------------------------
    # OpenEnv interface
    # ------------------------------------------------------------------

    def reset(self, task_id: str = "resource_allocation", seed: int = 42) -> Observation:
        """Initialise or restart the environment for the given task."""
        if task_id not in TASK_REGISTRY:
            raise ValueError(f"Unknown task_id '{task_id}'. Available: {list(TASK_REGISTRY)}")

        self._task_id = task_id
        self._seed = seed
        self._step_count = 0
        self._done = False

        task_cls = TASK_REGISTRY[task_id]
        self._task = task_cls()
        self._current_obs = self._task.reset(seed)
        return self._current_obs

    def step(self, action: Dict[str, Any]) -> Tuple[Observation, Reward, bool, Dict[str, Any]]:
        """
        Execute one step.

        action must be a dict matching the current task's expected payload.
        Returns (observation, reward, done, info).
        """
        if self._task is None or self._done:
            raise RuntimeError("Call reset() before step(), or episode is already done.")

        self._step_count += 1
        obs, reward, done, info = self._task.step(action)
        self._current_obs = obs
        self._done = done
        info["step_count"] = self._step_count
        return obs, reward, done, info

    def state(self) -> Dict[str, Any]:
        """Return the current environment state as a plain dict."""
        return {
            "task_id": self._task_id,
            "seed": self._seed,
            "step_count": self._step_count,
            "done": self._done,
            "current_observation": self._current_obs.model_dump() if self._current_obs else None,
        }

    def close(self) -> None:
        """No-op; present for API completeness."""
        pass
