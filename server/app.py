"""
FastAPI server exposing the OpenEnv interface via HTTP.
Runs on port 7860 (Hugging Face Spaces default).
"""
from __future__ import annotations
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from environment.env import AdversarialNegotiationEnv
from server.ui import HTML_PAGE
from environment.models import ResetRequest, StepRequest
from environment.tasks import TASK_REGISTRY

app = FastAPI(
    title="Adversarial Multi-Agent Negotiation Environment",
    description="OpenEnv environment for adversarial robustness and multi-agent trust research.",
    version="1.0.0",
)

# Single shared environment instance (stateful per session)
_env = AdversarialNegotiationEnv()


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "env": "adversarial-negotiation-env"}


@app.get("/", response_class=HTMLResponse)
def root() -> HTMLResponse:
    return HTMLResponse(content=HTML_PAGE, status_code=200)


@app.get("/info")
def info() -> Dict[str, Any]:
    return {
        "name": "adversarial-negotiation-env",
        "version": "1.0.0",
        "tasks": list(TASK_REGISTRY.keys()),
        "endpoints": ["/reset", "/step", "/state", "/health"],
    }


@app.post("/reset")
def reset(request: ResetRequest = None) -> Dict[str, Any]:
    """Reset the environment and return the initial observation."""
    try:
        if request is None:
            request = ResetRequest()
        obs = _env.reset(task_id=request.task_id, seed=request.seed)
        return obs.model_dump()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/step")
def step(request: StepRequest) -> Dict[str, Any]:
    """Execute one environment step and return (observation, reward, done, info)."""
    try:
        obs, reward, done, info = _env.step(request.action)
        return {
            "observation": obs.model_dump(),
            "reward": reward.model_dump(),
            "done": done,
            "info": info,
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/state")
def state() -> Dict[str, Any]:
    """Return the current environment state."""
    return _env.state()


def main():
    import uvicorn
    uvicorn.run("server.app:app", host="0.0.0.0", port=7860, reload=False)


if __name__ == "__main__":
    main()
