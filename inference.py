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
API_KEY = os.getenv("API_KEY") or os.getenv("HF_TOKEN")
IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME") or os.getenv("IMAGE_NAME")
OPENENV_BASE_URL = os.getenv("OPENENV_BASE_URL")

BENCHMARK = "permit_pathfinder"

TASKS: List[str] = ["easy_foodtruck", "medium_cafe", "hard_restaurant"]
MAX_STEPS_PER_TASK = {
    "easy_foodtruck": 20,
    "medium_cafe": 40,
    "hard_restaurant": 70,
}
SUCCESS_SCORE_THRESHOLD = 0.85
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


_LLM_FALLBACK_COUNT = 0


def parse_action(text: str, available_actions: list) -> PermitAction:
    """Parse LLM output into a PermitAction.

    On parse failure we return a SAFE, NON-MUTATING action (list) so the
    environment never advances on garbage input. This prevents the env
    from being trivially solvable by an agent that emits noise every turn.
    """
    global _LLM_FALLBACK_COUNT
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
        _LLM_FALLBACK_COUNT += 1
        log_diag(
            f"[WARN] llm_fallback_used total={_LLM_FALLBACK_COUNT} "
            f"raw={text[:80]!r}"
        )
        return PermitAction(action_type="list", permit_id=None)


def resolve_model_name(client: OpenAI) -> str:
    """Discover a valid model via the LiteLLM proxy. Falls back to
    the requested MODEL_NAME or the first proxy-served model."""
    requested = (MODEL_NAME or "").strip()
    try:
        models = list(client.models.list())
    except Exception as exc:
        raise RuntimeError(
            f"Failed to list models through LiteLLM proxy: {exc}"
        ) from exc

    ids = [m.id for m in models]
    if requested and requested in ids:
        log_diag(f"[INFO] Using requested model: {requested}")
        return requested
    if ids:
        log_diag(
            f"[WARN] MODEL_NAME '{requested}' not served by proxy. "
            f"Falling back to '{ids[0]}'."
        )
        return ids[0]
    if requested:
        log_diag(f"[WARN] Proxy returned no models; using requested '{requested}'.")
        return requested
    raise RuntimeError("LiteLLM proxy returned no models and no MODEL_NAME is set.")


def ensure_llm_proxy_call(client: OpenAI, model_name: str) -> None:
    """Make one guaranteed chat.completions.create call so the LiteLLM
    proxy registers at least one real inference request per run."""
    try:
        completion = client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "system",
                    "content": "You are a concise permit-navigation planning assistant.",
                },
                {
                    "role": "user",
                    "content": "Reply 'ready' if you can read this.",
                },
            ],
            max_tokens=16,
            temperature=0,
        )
    except Exception as exc:
        raise RuntimeError(
            f"LiteLLM proxy chat.completions.create failed: {exc}"
        ) from exc

    content = ""
    if completion and completion.choices:
        content = completion.choices[0].message.content or ""
    log_diag(f"[INFO] Proxy readiness OK with model '{model_name}': {content!r}")


def get_llm_action(
    client: OpenAI,
    obs_dict: dict,
    step: int,
    max_steps: int,
    model_name: str,
) -> PermitAction:
    try:
        completion = client.chat.completions.create(
            model=model_name,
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


def run_task(task_name: str, env, client: OpenAI, model_name: str) -> None:
    max_steps = MAX_STEPS_PER_TASK.get(task_name, 30)
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=task_name, env=BENCHMARK, model=model_name)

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
            action = get_llm_action(client, obs_dict, step, max_steps, model_name)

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

        # Final score = peak progress MINUS a small per-step penalty.
        # - max(rewards) rewards reaching a good state even if later
        #   actions nudge it down (e.g. waste penalties or missing-doc).
        # - step penalty (0.003 per step) rewards fast completion and
        #   punishes dawdling. Tuned so optimal play on all tiers
        #   (easy ~9, medium ~18, hard ~32 steps) always scores > 0.85:
        #   hard worst case = 1.0 - 0.003*32 = 0.904.
        if rewards:
            peak = max(rewards)
            score = peak - 0.003 * steps_taken
        else:
            score = 0.0
        score = min(max(score, 0.0), 1.0)
        success = score >= SUCCESS_SCORE_THRESHOLD
    except Exception as exc:
        log_diag(f"[ERROR] task {task_name} crashed: {exc}")
    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


def _wait_for_http(url: str, timeout_s: float = 40.0) -> bool:
    """Poll a URL until it returns 200 or timeout elapses."""
    import time
    import urllib.error
    import urllib.request

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if 200 <= resp.status < 500:
                    return True
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        except Exception:
            pass
        time.sleep(1)
    return False


def _launch_container_from_image(image_name: str):
    """Start the env container via subprocess, return (base_url, container_name).
    This sidesteps openenv-core's async from_docker_image() which is
    incompatible with our sync main."""
    import socket
    import subprocess
    import uuid

    # Find a free host port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        host_port = s.getsockname()[1]

    container_name = f"permit-env-{uuid.uuid4().hex[:8]}"
    log_diag(
        f"[INFO] docker run -d --rm --name {container_name} "
        f"-p {host_port}:8000 {image_name}"
    )
    try:
        subprocess.run(
            [
                "docker", "run", "-d", "--rm",
                "--name", container_name,
                "-p", f"{host_port}:8000",
                image_name,
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"docker run failed (exit {exc.returncode}): "
            f"{(exc.stderr or exc.stdout or '').strip()}"
        ) from exc

    base_url = f"http://localhost:{host_port}"
    if not _wait_for_http(f"{base_url}/health", timeout_s=45.0):
        log_diag(f"[WARN] {base_url}/health not ready after 45s")
    return base_url, container_name


def _connect_env():
    """Return (sync_client, container_name_or_None).

    container_name is set only when we launched the container ourselves;
    the caller must `docker stop` it on exit.
    """
    if OPENENV_BASE_URL:
        log_diag(f"[INFO] Connecting to env at {OPENENV_BASE_URL}")
        return PermitEnv(base_url=OPENENV_BASE_URL).sync(), None
    if IMAGE_NAME:
        base_url, container_name = _launch_container_from_image(IMAGE_NAME)
        log_diag(f"[INFO] Connecting to {base_url}")
        return PermitEnv(base_url=base_url).sync(), container_name
    log_diag("[INFO] Falling back to http://localhost:8000")
    return PermitEnv(base_url="http://localhost:8000").sync(), None


def main() -> None:
    if not API_KEY:
        log_diag("[FATAL] Neither API_KEY nor HF_TOKEN is set.")
        for t in TASKS:
            log_start(task=t, env=BENCHMARK, model=MODEL_NAME)
            log_end(success=False, steps=0, score=0.0, rewards=[])
        return

    log_diag(f"[INFO] API_BASE_URL = {API_BASE_URL}")
    log_diag(f"[INFO] MODEL_NAME   = {MODEL_NAME}")
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    # Discover a valid model via the proxy. This is also the first
    # mandatory proxy call — guarantees the provided API_KEY is used.
    try:
        resolved_model = resolve_model_name(client)
    except Exception as exc:
        log_diag(f"[FATAL] Unable to resolve model via proxy: {exc}")
        for t in TASKS:
            log_start(task=t, env=BENCHMARK, model=MODEL_NAME)
            log_end(success=False, steps=0, score=0.0, rewards=[])
        return

    # Second mandatory proxy call — confirms chat.completions works.
    try:
        ensure_llm_proxy_call(client, resolved_model)
    except Exception as exc:
        log_diag(f"[FATAL] Proxy readiness check failed: {exc}")
        for t in TASKS:
            log_start(task=t, env=BENCHMARK, model=resolved_model)
            log_end(success=False, steps=0, score=0.0, rewards=[])
        return

    env = None
    container_name = None
    try:
        env, container_name = _connect_env()
    except Exception as exc:
        log_diag(f"[FATAL] env connect failed: {exc}")
        for t in TASKS:
            log_start(task=t, env=BENCHMARK, model=resolved_model)
            log_end(success=False, steps=0, score=0.0, rewards=[])
        return

    try:
        try:
            env.reset()
        except Exception as exc:
            log_diag(f"[WARN] initial reset failed: {exc}")

        for task in TASKS:
            try:
                run_task(task, env, client, resolved_model)
            except Exception as exc:
                log_diag(f"[ERROR] run_task {task} crashed: {exc}")
                log_start(task=task, env=BENCHMARK, model=resolved_model)
                log_end(success=False, steps=0, score=0.0, rewards=[])
    finally:
        try:
            close_fn = getattr(env, "close", None)
            if close_fn is not None:
                close_fn()
        except Exception as exc:
            log_diag(f"[DEBUG] env.close() error: {exc}")
        if container_name:
            try:
                import subprocess
                subprocess.run(
                    ["docker", "stop", container_name],
                    capture_output=True,
                    timeout=20,
                    check=False,
                )
                log_diag(f"[INFO] stopped container {container_name}")
            except Exception as exc:
                log_diag(f"[DEBUG] docker stop failed: {exc}")


if __name__ == "__main__":
    main()
