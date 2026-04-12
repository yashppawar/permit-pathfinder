"""Generate expert trajectories for the PermitPathfinder HF Dataset.

Runs inference.py's LLM-driven agent across multiple seeds and tasks,
capturing structured episode data as JSONL.

Usage:
    API_KEY=$GROQ_KEY API_BASE_URL=https://api.groq.com/openai/v1 \
    MODEL_NAME=llama-3.3-70b-versatile \
    python scripts/generate_trajectories.py
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from openai import OpenAI
from server.permit_env_environment import PermitEnvironment, TASKS
from models import PermitAction

API_BASE_URL = os.getenv("API_BASE_URL", "https://api.groq.com/openai/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "llama-3.3-70b-versatile")
API_KEY = os.getenv("API_KEY") or os.getenv("HF_TOKEN")

SEEDS = list(range(15))
TASK_IDS = ["easy_foodtruck", "medium_cafe", "hard_restaurant"]
MAX_STEPS = {"easy_foodtruck": 20, "medium_cafe": 40, "hard_restaurant": 70}
OUTPUT = os.path.join(os.path.dirname(__file__), "..", "trajectories.jsonl")

SYSTEM_PROMPT = """You are an agent navigating a municipal permitting system to open a business.
Move each permit through: available -> submit -> approved -> pay -> paid -> inspect -> issued.
Reply with EXACTLY ONE JSON object: {"action_type": "<verb>", "permit_id": "<id_or_null>"}
Valid: submit, pay, inspect, query, list. Prioritize permits with no prereqs first."""


def ask_llm(client, obs_dict, step, max_steps):
    prompt = (
        f"Step {step}/{max_steps}\n"
        f"Budget: ${obs_dict['budget_remaining']:.2f}\n"
        f"Permits: {json.dumps(obs_dict['permits'])}\n"
        f"Available actions: {obs_dict['available_actions']}\n"
        f"Last error: {obs_dict.get('last_action_error') or 'none'}\n"
        f"Reply with one JSON action."
    )
    try:
        r = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=150,
        )
        text = (r.choices[0].message.content or "").strip()
        lb, rb = text.find("{"), text.rfind("}")
        if lb != -1 and rb != -1:
            text = text[lb:rb+1]
        data = json.loads(text)
        return data.get("action_type", "list"), data.get("permit_id")
    except Exception:
        return "list", None


def run_episode(client, task_name, seed):
    env = PermitEnvironment()
    obs = env.reset(seed=seed, task_name=task_name)

    steps = []
    max_s = MAX_STEPS[task_name]

    for step in range(1, max_s + 1):
        if obs.done:
            break

        obs_dict = {
            "budget_remaining": obs.budget_remaining,
            "permits": obs.permits,
            "available_actions": obs.available_actions,
            "last_action_error": obs.last_action_error,
        }

        action_type, permit_id = ask_llm(client, obs_dict, step, max_s)
        obs = env.step(PermitAction(action_type=action_type, permit_id=permit_id))

        steps.append({
            "step": step,
            "action_type": action_type,
            "permit_id": permit_id,
            "reward": round(float(obs.reward), 4),
            "done": obs.done,
            "error": obs.last_action_error,
        })

        if obs.done:
            break

    final_score = max(s["reward"] for s in steps) if steps else 0.0
    return {
        "task": task_name,
        "seed": seed,
        "model": MODEL_NAME,
        "steps": steps,
        "total_steps": len(steps),
        "final_score": round(final_score, 4),
        "success": final_score >= 0.85,
    }


def main():
    if not API_KEY:
        print("ERROR: Set API_KEY or HF_TOKEN", file=sys.stderr)
        sys.exit(1)

    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    total = len(SEEDS) * len(TASK_IDS)
    done = 0

    with open(OUTPUT, "w") as f:
        for task in TASK_IDS:
            for seed in SEEDS:
                done += 1
                print(f"[{done}/{total}] {task} seed={seed} ...", end=" ", flush=True)
                try:
                    episode = run_episode(client, task, seed)
                    f.write(json.dumps(episode) + "\n")
                    f.flush()
                    print(f"score={episode['final_score']:.3f} steps={episode['total_steps']}")
                    # Small delay to avoid rate limits
                    time.sleep(0.5)
                except Exception as exc:
                    print(f"ERROR: {exc}")

    print(f"\nDone. Written to {OUTPUT}")


if __name__ == "__main__":
    main()
