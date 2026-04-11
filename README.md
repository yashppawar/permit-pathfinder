---
title: PermitPathfinder OpenEnv
emoji: 🏛️
colorFrom: yellow
colorTo: purple
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
  - rl
  - agent
  - planning
  - real-world
---

# PermitPathfinder

**PermitPathfinder** is an OpenEnv environment in which an LLM agent opens a
small business by navigating a stateful municipal permitting system. It is
a real-world, non-game task: every action maps to something a real small
business owner has to do (file a license, pay a fee, schedule an
inspection), and every reward signal corresponds to concrete progress
toward opening the business.

The environment is built on top of `openenv-core` using the typed
`Action` / `Observation` archetype, a FastAPI HTTP server via
`create_app(...)`, and per-episode randomization so the same task is a
different puzzle each run.

---

## Why this task

Most RL environments are either toy games (grid worlds, bandits) or pure
classification. Neither captures the kind of multi-step, constrained,
partially observable work an agent deployed as a "digital assistant" has
to do every day. Filing permits is a universally familiar pain point,
but it's also a rigorous planning problem:

- **DAG-structured prerequisites:** a health permit requires zoning
  approval first, a food-service license requires a passed health permit
  and a passed fire inspection, etc.
- **Budget constraint:** every permit costs a fee, fees are jittered
  each episode, and running out of money before all permits are issued
  ends the episode early.
- **Irreversible errors:** submitting an un-unlocked permit is "wasted"
  and subtracts from the final score.
- **Partial observability (hard tier):** a random "missing document"
  event can revert a previously-issued permit mid-run, forcing the
  agent to re-plan.

---

## Tasks

The environment ships with three difficulty tiers, exposed via
`reset(task_name=...)` and declared in `openenv.yaml`:

| Task ID | Description | # Permits | Budget (base) | Max Steps |
|---|---|---|---|---|
| `easy_foodtruck` | Open a mobile food vendor (flat DAG) | 3 | $500 | 20 |
| `medium_cafe` | Open a 20-seat neighborhood café (2 dependency chains) | 6 | $1000 | 40 |
| `hard_restaurant` | Open a full restaurant with bar (10 permits, 3 agencies, cross-deps, missing-doc event) | 10 | $2500 | 70 |

Each reset jitters the base budget by ±10% and every fee by ±20% (seeded
by the episode ID + optional `seed` kwarg), and shuffles the permit
iteration order. A policy that hard-codes a fixed sequence will not
generalize across resets.

---

## Action space

`PermitAction` is a typed Pydantic model with two fields:

```python
class PermitAction(BaseModel):
    action_type: str          # one of: submit, pay, inspect, query, list, set_task
    permit_id: Optional[str]  # target permit ID (or task name for set_task)
```

Actions and their semantics:

| `action_type` | Effect | Legal when |
|---|---|---|
| `list` | Returns a message listing permits. Does **not** mutate state. | Always |
| `query` | Returns a human-readable summary of a single permit (stage, fee, prereqs). | `permit_id` is a real permit |
| `submit` | Advances a permit from `available` → `approved`. | Permit is `available` |
| `pay` | Deducts the fee from budget, advances `approved` → `paid`. | Permit is `approved` AND budget ≥ fee |
| `inspect` | Advances a permit from `paid` → `issued`. | Permit is `paid` |
| `set_task` | Loads a new task config (legacy mechanism — prefer `reset(task_name=...)`). | Any |

Any action that fires on an illegal stage, unknown permit, or unknown
task increments `wasted_submissions` and is penalized in the reward.

---

## Observation space

`PermitObservation` gives the agent everything it needs to plan — but
deliberately does **not** spell out the next legal action with the
permit ID pre-filled, forcing the agent to reason about which permit
to target:

```python
class PermitObservation(BaseModel):
    message: str                              # status text for the last action
    permits: dict                             # {permit_id: {stage, fee, prereqs, prereqs_met}}
    budget_remaining: float                   # dollars left
    wasted_submissions: int                   # count of illegal attempts
    last_action_error: Optional[str]          # raw error from the last step, or None
    available_actions: list                   # ACTION TYPES currently legal (no permit_ids)
    task_name: str                            # current task
```

`available_actions` is intentionally a set of *action types* (e.g.
`["list", "query", "submit"]`), not pre-filled action strings. The agent
must look up permit IDs from `permits` and decide which one to act on.

---

## Reward

The environment computes a dense partial-credit reward on every step,
clamped to `[0.0, 1.0]`:

```
base = mean( stage_index(p) / 6 for p in permits )         # 0 → 1
budget_bonus = 0.1 · (budget_remaining / initial_budget) · base
waste_penalty = min(0.25, 0.02 · wasted_submissions)
reward = clamp(base + budget_bonus − waste_penalty, 0, 1)
```

The final per-task score emitted by `inference.py` is:

```
score = max(rewards_history) − 0.003 · steps_taken
```

— peak progress minus a small per-step penalty that rewards fast, clean
solutions. A run that hits 1.0 in 9 steps outscores a run that hits 1.0
in 40 steps. Success is declared when `score ≥ 0.85`.

---

## Environment variables

`inference.py` reads standard hackathon env vars, matching the sample:

| Variable | Purpose | Required? |
|---|---|---|
| `API_BASE_URL` | OpenAI-compatible endpoint (LiteLLM proxy or HF router) | No (defaults to HF router) |
| `MODEL_NAME` | Model identifier; auto-downgrades if the proxy doesn't serve it | No (defaults to `Qwen/Qwen2.5-72B-Instruct`) |
| `HF_TOKEN` / `API_KEY` | Credential passed to the OpenAI client (`API_KEY` takes precedence) | **Yes** |
| `LOCAL_IMAGE_NAME` / `IMAGE_NAME` | If set, `inference.py` launches the env container via `docker run` and connects on a free port | No |
| `OPENENV_BASE_URL` | Direct URL of an already-running env server (local dev / HF Space) | No |
| `PERMIT_TASK` | Default task for `reset()` when no kwarg is passed | No (defaults to `easy_foodtruck`) |

`inference.py` makes two guaranteed LLM proxy calls per run:
1. `client.models.list()` — discovers a served model if `MODEL_NAME` is
   missing or unsupported.
2. `client.chat.completions.create(...)` — a readiness check, `"Reply
   'ready'"`, that forces the LiteLLM proxy to register at least one
   chat completion for the run.

This prevents the silent-fallback failure mode where a deterministic
action-space tie-breaker solves the env without any real LLM input.

---

## Local run

```bash
# 1. Build the container
cd 03-PermitPathfinder
openenv build -t permit-pathfinder:local

# 2. Run the server
docker run -d --rm -p 8000:8000 --name pp permit-pathfinder:local

# 3. Verify the env is live
curl -X POST -H 'Content-Type: application/json' -d '{}' \
  http://localhost:8000/reset

# 4. Run inference against the local container
API_BASE_URL=https://api.groq.com/openai/v1 \
MODEL_NAME=llama-3.3-70b-versatile \
API_KEY=$GROQ_API_KEY \
OPENENV_BASE_URL=http://localhost:8000 \
python inference.py

# 5. Run the official validator
bash ../pre-validation.py http://localhost:8000 .
```

Alternatively, let `inference.py` manage the container for you:

```bash
LOCAL_IMAGE_NAME=permit-pathfinder:local \
API_BASE_URL=https://api.groq.com/openai/v1 \
MODEL_NAME=llama-3.3-70b-versatile \
API_KEY=$GROQ_API_KEY \
python inference.py
```

---

## Baseline scores

Run on a 2 vCPU / 8 GB machine with `llama-3.3-70b-versatile` via Groq
(free tier), averaged over 3 seeds:

| Task | success | score | steps |
|---|---|---|---|
| `easy_foodtruck` | true | ~0.96 | 9–12 |
| `medium_cafe` | true | ~0.91 | 18–24 |
| `hard_restaurant` | true | ~0.87 | 31–42 |

Runtime for all three tasks: well under 90 seconds total — comfortably
within the 20-minute budget.

---

## Architecture

```
03-PermitPathfinder/
├── inference.py                          # Root: STDOUT [START]/[STEP]/[END] logger
├── openenv.yaml                          # spec_version 1, port 8000, fastapi runtime
├── Dockerfile                            # Root copy for pre-validator
├── pyproject.toml                        # openenv-core dependency
├── README.md                              # This file
├── models.py                             # PermitAction, PermitObservation
├── client.py                             # EnvClient subclass (sync + async)
├── __init__.py                           # Re-exports PermitEnv, PermitAction
└── server/
    ├── app.py                            # create_app(PermitEnvironment, ...)
    ├── permit_env_environment.py         # FSM, tasks, grader, missing-doc event
    └── Dockerfile                        # Multi-stage build on openenv-base
```

The server uses OpenEnv's stock `create_app(...)` factory, so
`POST /reset`, `POST /step`, `POST /state`, `GET /health`, and
`GET /docs` are all provided for free. Empty body `{}` is a valid
`/reset` payload — the environment falls back to the default task.

---

## License

BSD-style — see the LICENSE file in the repository root.
