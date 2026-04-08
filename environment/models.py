from __future__ import annotations
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class AgentState(BaseModel):
    agent_id: str
    role: str  # "honest" | "adversarial" | "byzantine" | "negotiator"
    reported_value: Optional[Any] = None
    extra: Dict[str, Any] = Field(default_factory=dict)


class Observation(BaseModel):
    task_id: str
    round: int
    max_rounds: int
    agents: List[AgentState]
    history: List[Dict[str, Any]] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    prompt: str = ""  # human-readable description for the LLM agent


class Action(BaseModel):
    task_id: str
    payload: Dict[str, Any]


class Reward(BaseModel):
    value: float = Field(ge=0.0, le=1.0)
    breakdown: Dict[str, Any] = Field(default_factory=dict)
    done: bool = False
    info: Dict[str, Any] = Field(default_factory=dict)


class ResetRequest(BaseModel):
    task_id: str = "resource_allocation"
    seed: int = 42


class StepRequest(BaseModel):
    action: Dict[str, Any]
