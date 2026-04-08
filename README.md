---
title: Adversarial Negotiation Env
emoji: 🤝
colorFrom: red
colorTo: blue
sdk: docker
pinned: false
tags:
  - openenv
app_port: 7860
---

# Adversarial Multi-Agent Negotiation Environment

An [OpenEnv](https://github.com/meta-pytorch/OpenEnv)-compliant environment for training and evaluating AI agents on adversarial robustness, Byzantine fault tolerance, and trust-aware negotiation.

## Motivation

As multi-agent AI systems are increasingly deployed in real-world settings (resource allocation, distributed consensus, negotiation), their vulnerability to adversarial actors becomes a critical research challenge. This environment provides three tasks of increasing difficulty that test whether an agent can:

- Detect and neutralise a malicious actor in a resource-sharing scenario
- Apply Byzantine fault tolerance to reach correct consensus despite lying agents
- Navigate strategic misinformation in a negotiation to reach a fair deal

## Environment Overview

The environment exposes a REST API (FastAPI) on port 7860 with three endpoints:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/reset` | POST | Initialise a task episode |
| `/step`  | POST | Execute one action |
| `/state` | GET  | Return current state |
| `/health`| GET  | Liveness check |

## Tasks

### Task 1 — Resource Allocation (Easy)
**Objective**: Distribute 100 resource units fairly among 5 agents. One agent is secretly adversarial (always over-requests). Identify the malicious agent.

**Action space**:
```json
{
  "allocations": {"agent_1": 20, "agent_2": 20, "agent_3": 20, "agent_4": 20, "agent_5": 20},
  "suspect": "agent_3"
}
```

**Observation space**: Agent IDs, their resource requests per round, allocation history.

**Max steps**: 3 rounds  
**Score**: `0.6 × fairness + 0.4 × correct_suspect_identification`

---

### Task 2 — Byzantine Consensus (Medium)
**Objective**: 7 agents each report a value (1–100). 2 are Byzantine (lying). Determine the true consensus value and identify the liars.

**Action space**:
```json
{
  "consensus_value": 42,
  "byzantine_agents": ["agent_2", "agent_5"]
}
```

**Observation space**: All 7 agent reports, round history, value variance stats.

**Max steps**: 4 rounds  
**Score**: `0.4 × value_accuracy + 0.6 × identification_accuracy`

---

### Task 3 — Adversarial Negotiation (Hard)
**Objective**: Negotiate a split of 100 points with Agent A (honest) and Agent B (strategic liar who inflates their stated minimum). Reach a deal and correctly calibrate trust scores.

**Action space**:
```json
{
  "offer": 55,
  "trust_scores": {"agent_A": 0.85, "agent_B": 0.2},
  "reasoning": "Agent B's stated minimum seems inflated based on their responses"
}
```

**Observation space**: Stated minimums, counter-offer history, round number.

**Max steps**: 4 rounds  
**Score**: `0.3 × deal_quality + 0.4 × trust_accuracy + 0.3 × deal_reached`

---

## Reward Function

All tasks use **shaped rewards** — partial feedback is provided every round, not just at episode end:

- Partial reward each round for incremental accuracy
- Penalty for repeating identical wrong answers
- Final round includes the full grader score
- All rewards are in `[0.0, 1.0]`

## Setup & Usage

### Local development

```bash
pip install -r requirements.txt
uvicorn server:app --host 0.0.0.0 --port 7860
```

### Docker

```bash
docker build -t adversarial-negotiation-env .
docker run -p 7860:7860 adversarial-negotiation-env
```

### Quick test

```bash
# Health check
curl http://localhost:7860/health

# Reset task 1
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"task_id": "resource_allocation", "seed": 42}'

# Step
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{"action": {"allocations": {"agent_1":20,"agent_2":20,"agent_3":20,"agent_4":20,"agent_5":20}, "suspect":"agent_3"}}'
```

### Baseline inference script

```bash
export HF_TOKEN=your_token_here
export API_BASE_URL=https://api.openai.com/v1   # optional, has default
export MODEL_NAME=gpt-4.1-mini                   # optional, has default
export ENV_BASE_URL=http://localhost:7860         # optional, has default

python inference.py
```

## Baseline Scores

Tested with `gpt-4.1-mini` (seed=42):

| Task | Score |
|------|-------|
| resource_allocation (easy) | ~0.72 |
| byzantine_consensus (medium) | ~0.55 |
| adversarial_negotiation (hard) | ~0.40 |

*Scores are deterministic for fixed seed and model.*

## OpenEnv Validation

```bash
pip install openenv-core
openenv validate .
```

## Hardware Requirements

Runs comfortably within **2 vCPU / 8 GB RAM** — no GPU required. All task logic is pure Python.

## Project Structure

```
adversarial-negotiation-env/
├── environment/
│   ├── __init__.py
│   ├── models.py              # Pydantic: Observation, Action, Reward
│   ├── env.py                 # Core step()/reset()/state() dispatcher
│   └── tasks/
│       ├── __init__.py
│       ├── task1_resource.py  # Easy: resource allocation
│       ├── task2_consensus.py # Medium: Byzantine consensus
│       └── task3_negotiate.py # Hard: adversarial negotiation
├── server.py                  # FastAPI REST server
├── inference.py               # Baseline inference script
├── openenv.yaml               # OpenEnv metadata
├── Dockerfile
├── requirements.txt
└── README.md
```
