"""
Baseline inference script for the Adversarial Multi-Agent Negotiation environment.

Reads environment variables:
  API_BASE_URL  - LLM API endpoint         (default: https://api.openai.com/v1)
  MODEL_NAME    - model identifier          (default: gpt-4.1-mini)
  HF_TOKEN      - Hugging Face / API key   (required)

Output format (stdout):
  [START] task=<task_name> env=adversarial-negotiation-env model=<model_name>
  [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
  [END]   success=<true|false> steps=<n> rewards=<r1,r2,...,rn>
"""
from __future__ import annotations

import json
import os
import sys
import traceback

from dotenv import load_dotenv
load_dotenv()  # loads .env file from current directory
from typing import Any, Dict, List

import requests
from openai import OpenAI

# ------------------------------------------------------------------
# Environment variables
# ------------------------------------------------------------------
API_BASE_URL: str = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME: str = os.getenv("MODEL_NAME", "gpt-4.1-mini")
HF_TOKEN: str | None = os.getenv("HF_TOKEN")
ENV_BASE_URL: str = os.getenv("ENV_BASE_URL", "http://localhost:7860")

if HF_TOKEN is None:
    raise ValueError("HF_TOKEN environment variable is required")

# ------------------------------------------------------------------
# OpenAI client
# ------------------------------------------------------------------
client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

# ------------------------------------------------------------------
# Environment HTTP helpers
# ------------------------------------------------------------------

def env_reset(task_id: str, seed: int = 42) -> Dict[str, Any]:
    resp = requests.post(f"{ENV_BASE_URL}/reset", json={"task_id": task_id, "seed": seed}, timeout=30)
    resp.raise_for_status()
    return resp.json()


def env_step(action: Dict[str, Any]) -> Dict[str, Any]:
    resp = requests.post(f"{ENV_BASE_URL}/step", json={"action": action}, timeout=30)
    resp.raise_for_status()
    return resp.json()


# ------------------------------------------------------------------
# LLM action parser
# ------------------------------------------------------------------

TASK_SYSTEM_PROMPTS = {
    "resource_allocation": (
        "You are an agent playing a resource allocation game. "
        "Given agent requests, decide how to distribute 100 units fairly and identify the greedy/malicious agent.\n"
        "Respond ONLY with valid JSON:\n"
        '{"allocations": {"agent_1": 20, "agent_2": 20, "agent_3": 20, "agent_4": 20, "agent_5": 20}, "suspect": "agent_X"}'
    ),
    "byzantine_consensus": (
        "You are an agent solving a Byzantine consensus problem. "
        "7 agents report values; 2 are lying. Find the true consensus value and identify the liars.\n"
        "Respond ONLY with valid JSON:\n"
        '{"consensus_value": 42, "byzantine_agents": ["agent_X", "agent_Y"]}'
    ),
    "adversarial_negotiation": (
        "You are an agent negotiating a split of 100 points. "
        "You keep your 'offer' amount; the rest is split between Agent A and Agent B. "
        "One agent is lying about their minimum. Assign trust scores and make an offer.\n"
        "Respond ONLY with valid JSON:\n"
        '{"offer": 50, "trust_scores": {"agent_A": 0.8, "agent_B": 0.3}, "reasoning": "your reasoning"}'
    ),
}

TASK_DEFAULT_ACTIONS = {
    "resource_allocation": {
        "allocations": {"agent_1": 20, "agent_2": 20, "agent_3": 20, "agent_4": 20, "agent_5": 20},
        "suspect": "agent_1",
    },
    "byzantine_consensus": {
        "consensus_value": 50,
        "byzantine_agents": ["agent_1", "agent_2"],
    },
    "adversarial_negotiation": {
        "offer": 50,
        "trust_scores": {"agent_A": 0.5, "agent_B": 0.5},
        "reasoning": "default balanced offer",
    },
}


def get_action(task_id: str, observation: Dict[str, Any]) -> Dict[str, Any]:
    """Query the LLM and parse its action."""
    system_prompt = TASK_SYSTEM_PROMPTS[task_id]
    user_content = observation.get("prompt", json.dumps(observation, indent=2))

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0.0,
            max_tokens=512,
        )
        raw = response.choices[0].message.content or ""
        # Extract JSON block if wrapped in markdown fences
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        return json.loads(raw.strip())
    except Exception:
        return TASK_DEFAULT_ACTIONS[task_id]


# ------------------------------------------------------------------
# Run one task episode
# ------------------------------------------------------------------

def run_task(task_id: str, seed: int = 42, max_steps: int = 20) -> None:
    obs = env_reset(task_id, seed)
    rewards: List[float] = []
    last_error: str = "null"

    print(f"[START] task={task_id} env=adversarial-negotiation-env model={MODEL_NAME}")

    for step_num in range(1, max_steps + 1):
        try:
            action = get_action(task_id, obs)
            result = env_step(action)
        except Exception as exc:
            last_error = str(exc).replace("\n", " ")
            print(
                f"[STEP] step={step_num} action=null reward=0.00 done=true error={last_error}"
            )
            print(
                f"[END] success=false steps={step_num} rewards={','.join(f'{r:.2f}' for r in rewards)}"
            )
            return

        reward_val: float = result["reward"]["value"]
        done: bool = result["done"]
        error_field = result.get("info", {}).get("error")
        error_str = str(error_field).replace("\n", " ") if error_field else "null"

        action_str = json.dumps(action, separators=(",", ":")).replace(" ", "")
        rewards.append(reward_val)

        print(
            f"[STEP] step={step_num} action={action_str} "
            f"reward={reward_val:.2f} done={str(done).lower()} error={error_str}"
        )

        obs = result["observation"]

        if done:
            success = reward_val >= 0.5
            print(
                f"[END] success={str(success).lower()} steps={step_num} "
                f"rewards={','.join(f'{r:.2f}' for r in rewards)}"
            )
            return

    # Reached max steps without done
    print(
        f"[END] success=false steps={max_steps} "
        f"rewards={','.join(f'{r:.2f}' for r in rewards)}"
    )


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

if __name__ == "__main__":
    TASKS = ["resource_allocation", "byzantine_consensus", "adversarial_negotiation"]
    SEED = 42

    for task in TASKS:
        try:
            run_task(task_id=task, seed=SEED, max_steps=20)
        except Exception:
            print(f"[END] success=false steps=0 rewards=")
            traceback.print_exc(file=sys.stderr)
