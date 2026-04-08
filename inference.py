"""
PermitPathfinder inference script.

Runs the three PermitPathfinder tasks (easy_foodtruck, medium_cafe,
hard_restaurant) against a running PermitEnvironment, driven by an
LLM via the OpenAI-compatible API.

STDOUT FORMAT (strict):
    [START] task=<task_name> env=<benchmark> model=<model_name>
    [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...,rn>

Required env vars:
    API_BASE_URL   The OpenAI-compatible endpoint.
    MODEL_NAME     The model identifier.
    HF_TOKEN       The API key (Hugging Face token or any OpenAI-compatible key).

Optional env vars:
    LOCAL_IMAGE_NAME / IMAGE_NAME   Local Docker image for from_docker_image().
    OPENENV_BASE_URL                 Direct base_url for a running env server.
"""

import json
import os
import sys
from typing import List, Optional

from openai import OpenAI

try:
    from permit_env import PermitAction, PermitEnv  # type: ignore
except ImportError:
    from client import PermitEnv  # type: ignore
    from models import PermitAction  # type: ignore


# ---------- Environment configuration ----------
API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-72B-Instruct"
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME") or os.getenv("IMAGE_NAME")
OPENENV_BASE_URL = os.getenv("OPENENV_BASE_URL")

BENCHMARK = "permit_pathfinder"

TASKS: List[str] = ["easy_foodtruck", "medium_cafe", "hard_restaurant"]
MAX_STEPS_PER_TASK = {
    "easy_foodtruck": 20,
    "medium_cafe": 40,
    "hard_restaurant": 70,
}
SUCCESS_SCORE_THRESHOLD = 0.5
TEMPERATURE = 0.2
LLM_MAX_TOKENS = 200


# ---------- Log format (verbatim from spec) ----------

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(
    step: int, action: str, reward: float, done: bool, error: Optional[str]
) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} "
        f"done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} "
        f"score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


def log_diag(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ---------- LLM interaction ----------

SYSTEM_PROMPT = """You are an agent navigating a municipal permitting system to open a business.

You must move each required permit through stages:
  available -> submit -> approved -> pay -> paid -> inspect -> issued

A permit becomes 'available' only when all its prerequisites are 'issued'.

Each turn, reply with EXACTLY ONE JSON object and nothing else:
  {"action_type": "<action>", "permit_id": "<permit_id_or_null>"}

Valid action_type values: submit, pay, inspect, query, list, set_task

Strategy tips:
  - Start with 'list' to see all permits
  - Prioritize permits with no prereqs first
  - Only submit when stage == 'available'
  - Only pay when stage == 'approved' and you have enough budget
  - Only inspect when stage == 'paid'
  - Watch for last_action_error - do NOT repeat a failing action
"""


def build_user_prompt(obs_dict: dict, step: int, max_steps: int) -> str:
    return (
        f"Step {step}/{max_steps}\n"
        f"Task: {obs_dict.get('task_name')}\n"
        f"Budget remaining: ${obs_dict.get('budget_remaining', 0):.2f}\n"
        f"Wasted submissions: {obs_dict.get('wasted_submissions', 0)}\n"
        f"Last error: {obs_dict.get('last_action_error') or 'none'}\n"
        f"Last message: {obs_dict.get('message', '')}\n"
        f"Permits: {json.dumps(obs_dict.get('permits', {}))}\n"
        f"Available actions: {obs_dict.get('available_actions', [])}\n"
        f"Reply with one JSON action."
    )


def parse_action(text: str, available_actions: list) -> PermitAction:
    """Parse LLM output into a PermitAction. Fallback to first legal action on error."""
    text = (text or "").strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    try:
        data = json.loads(text)
        atype = str(data.get("action_type", "list")).strip().lower()
        pid = data.get("permit_id")
        if pid in (None, "null", ""):
            pid = None
        else:
            pid = str(pid)
        return PermitAction(action_type=atype, permit_id=pid)
    except Exception:
        for a in available_actions:
            if a.startswith(("submit", "pay", "inspect")):
                at = a.split("(", 1)[0].strip()
                pid = a.split("'", 2)[1] if "'" in a else None
                return PermitAction(action_type=at, permit_id=pid)
        return PermitAction(action_type="list", permit_id=None)


def get_llm_action(
    client: OpenAI, obs_dict: dict, step: int, max_steps: int
) -> PermitAction:
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(obs_dict, step, max_steps)},
            ],
            temperature=TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
            stream=False,
        )
        text = (completion.choices[0].message.content or "").strip()
        return parse_action(text, obs_dict.get("available_actions", []))
    except Exception as exc:
        log_diag(f"[DEBUG] LLM request failed: {exc}")
        return parse_action("", obs_dict.get("available_actions", []))


# ---------- Per-task runner ----------

def obs_to_dict(obs) -> dict:
    return {
        "task_name": getattr(obs, "task_name", "unknown"),
        "budget_remaining": getattr(obs, "budget_remaining", 0.0),
        "wasted_submissions": getattr(obs, "wasted_submissions", 0),
        "last_action_error": getattr(obs, "last_action_error", None),
        "message": getattr(obs, "message", ""),
        "permits": getattr(obs, "permits", {}) or {},
        "available_actions": getattr(obs, "available_actions", []) or [],
    }


def run_task(task_name: str, env, client: OpenAI) -> None:
    max_steps = MAX_STEPS_PER_TASK.get(task_name, 30)
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    try:
        # Switch to the target task (env persists across tasks)
        result = env.step(
            PermitAction(action_type="set_task", permit_id=task_name)
        )
        obs = result.observation

        for step in range(1, max_steps + 1):
            if getattr(result, "done", False):
                break

            obs_dict = obs_to_dict(obs)
            action = get_llm_action(client, obs_dict, step, max_steps)

            try:
                result = env.step(action)
            except Exception as exc:
                log_step(
                    step=step,
                    action=f"{action.action_type}({action.permit_id})",
                    reward=0.0,
                    done=False,
                    error=str(exc),
                )
                break

            obs = result.observation
            reward_val = float(result.reward or 0.0)
            err = getattr(obs, "last_action_error", None)
            action_str = f"{action.action_type}({action.permit_id or ''})"

            rewards.append(reward_val)
            steps_taken = step
            log_step(
                step=step,
                action=action_str,
                reward=reward_val,
                done=bool(result.done),
                error=err,
            )
            if result.done:
                break

        if rewards:
            score = rewards[-1]
        score = min(max(score, 0.0), 1.0)
        success = score >= SUCCESS_SCORE_THRESHOLD
    except Exception as exc:
        log_diag(f"[ERROR] task {task_name} crashed: {exc}")
    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


def _connect_env():
    """Return a sync-wrapped PermitEnv client via one of the supported modes."""
    if OPENENV_BASE_URL:
        log_diag(f"[INFO] Connecting to env at {OPENENV_BASE_URL}")
        return PermitEnv(base_url=OPENENV_BASE_URL).sync()
    if IMAGE_NAME:
        log_diag(f"[INFO] Launching env from docker image {IMAGE_NAME}")
        return PermitEnv.from_docker_image(IMAGE_NAME).sync()
    log_diag("[INFO] Falling back to http://localhost:8000")
    return PermitEnv(base_url="http://localhost:8000").sync()


def main() -> None:
    if not API_KEY:
        log_diag("[FATAL] No HF_TOKEN or API_KEY set.")
        for t in TASKS:
            log_start(task=t, env=BENCHMARK, model=MODEL_NAME)
            log_end(success=False, steps=0, score=0.0, rewards=[])
        return

    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    try:
        env = _connect_env()
    except Exception as exc:
        log_diag(f"[FATAL] env connect failed: {exc}")
        for t in TASKS:
            log_start(task=t, env=BENCHMARK, model=MODEL_NAME)
            log_end(success=False, steps=0, score=0.0, rewards=[])
        return

    try:
        try:
            env.reset()
        except Exception as exc:
            log_diag(f"[WARN] initial reset failed: {exc}")

        for task in TASKS:
            try:
                run_task(task, env, client)
            except Exception as exc:
                log_diag(f"[ERROR] run_task {task} crashed: {exc}")
                log_start(task=task, env=BENCHMARK, model=MODEL_NAME)
                log_end(success=False, steps=0, score=0.0, rewards=[])
    finally:
        try:
            close_fn = getattr(env, "close", None)
            if close_fn is not None:
                close_fn()
        except Exception as exc:
            log_diag(f"[DEBUG] env.close() error: {exc}")


if __name__ == "__main__":
    main()
