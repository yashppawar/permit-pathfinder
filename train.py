"""
PermitPathfinder GRPO Training Script.

Trains an LLM to navigate the permit DAG using TRL's GRPOTrainer with
the PermitPathfinder OpenEnv as the reward source.

Follows the official TRL OpenEnv integration pattern:
  https://huggingface.co/docs/trl/v0.25.0/openenv

Requirements:
  - 2 GPUs (1 for vLLM inference server, 1 for GRPO training)
  - PermitPathfinder env running (Docker or local)
  - vLLM serving a base model

Usage:
  # Terminal 1: Start the env
  docker run -d -p 8001:8000 permit-pathfinder:local

  # Terminal 2: Start vLLM inference server
  CUDA_VISIBLE_DEVICES=0 trl vllm-serve \\
      --model Qwen/Qwen2.5-0.5B-Instruct \\
      --host 0.0.0.0 --port 8000

  # Terminal 3: Run GRPO training
  CUDA_VISIBLE_DEVICES=1 python train.py

NOTE: This is a proof-of-concept demonstrating the env plugs into a real
RL training loop. Full convergence requires a larger model (7B+) and
more compute. The 0.5B model is chosen to minimize resource requirements
for demonstration purposes.
"""

import json
import os
import sys
from typing import Dict, List, Optional

import requests
from datasets import Dataset
from transformers import AutoTokenizer

# Ensure local imports work
sys.path.insert(0, os.path.dirname(__file__))

from client import PermitEnv
from models import PermitAction

# ---------- Configuration ----------

ENV_URL = os.getenv("ENV_URL", "http://localhost:8001")
VLLM_URL = os.getenv("VLLM_URL", "http://localhost:8000")
MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
MAX_TURNS = 20  # max steps per episode
TASKS = ["easy_foodtruck", "medium_cafe", "hard_restaurant"]

SYSTEM_PROMPT = """You are an agent navigating a municipal permitting system to open a business.
Move each permit through: available -> submit -> approved -> pay -> paid -> inspect -> issued.
Reply with EXACTLY ONE JSON object: {"action_type": "<verb>", "permit_id": "<id_or_null>"}
Valid: submit, pay, inspect, query, list. Prioritize permits with no prereqs first."""


# ---------- Reward functions ----------

def reward_env_score(completions: List[str], **kwargs: Optional[Dict]) -> List[float]:
    """Primary reward: environment score from the permit FSM."""
    rewards = kwargs.get("env_reward")
    return [float(r) for r in rewards] if rewards else [0.0] * len(completions)


def reward_efficiency(completions: List[str], **kwargs: Optional[Dict]) -> List[float]:
    """Bonus for completing tasks in fewer steps."""
    steps = kwargs.get("steps_taken")
    if not steps:
        return [0.0] * len(completions)
    # Normalize: fewer steps = higher bonus (max 1.0 for 9 steps, 0.0 for 70+)
    return [max(0.0, 1.0 - s / 70.0) for s in steps]


def reward_no_waste(completions: List[str], **kwargs: Optional[Dict]) -> List[float]:
    """Penalty for wasted submissions (illegal actions)."""
    wasted = kwargs.get("wasted_submissions")
    if not wasted:
        return [0.0] * len(completions)
    return [max(-1.0, -0.1 * w) for w in wasted]


# ---------- Rollout function ----------

def make_user_prompt(obs_dict: dict, step: int) -> str:
    return (
        f"Step {step}/{MAX_TURNS}\n"
        f"Budget: ${obs_dict.get('budget_remaining', 0):.2f}\n"
        f"Permits: {json.dumps(obs_dict.get('permits', {}))}\n"
        f"Available actions: {obs_dict.get('available_actions', [])}\n"
        f"Last error: {obs_dict.get('last_action_error') or 'none'}\n"
        f"Reply with one JSON action."
    )


def parse_action(text: str) -> PermitAction:
    """Parse LLM completion into a PermitAction."""
    text = text.strip()
    lb, rb = text.find("{"), text.rfind("}")
    if lb != -1 and rb != -1:
        text = text[lb:rb + 1]
    try:
        data = json.loads(text)
        return PermitAction(
            action_type=str(data.get("action_type", "list")),
            permit_id=data.get("permit_id"),
        )
    except Exception:
        return PermitAction(action_type="list", permit_id=None)


def request_vllm_completion(prompt: str, args, tokenizer) -> dict:
    """Generate a completion via the vLLM inference server."""
    payload = {
        "prompt": prompt,
        "max_tokens": 150,
        "temperature": getattr(args, "temperature", 0.7),
        "n": 1,
    }
    try:
        resp = requests.post(f"{VLLM_URL}/v1/completions", json=payload, timeout=30)
        resp.raise_for_status()
        result = resp.json()
        text = result["choices"][0]["text"]
        prompt_ids = tokenizer.encode(prompt)
        completion_ids = tokenizer.encode(text)
        return {
            "prompt_ids": prompt_ids,
            "completion_ids": completion_ids,
            "logprobs": [0.0] * len(completion_ids),  # placeholder
            "text": text,
        }
    except Exception as exc:
        print(f"[WARN] vLLM request failed: {exc}", file=sys.stderr)
        fallback = '{"action_type": "list", "permit_id": null}'
        return {
            "prompt_ids": tokenizer.encode(prompt),
            "completion_ids": tokenizer.encode(fallback),
            "logprobs": [0.0] * len(tokenizer.encode(fallback)),
            "text": fallback,
        }


def rollout_func(prompts, args, processing_class):
    """Custom rollout: run one PermitPathfinder episode per prompt.

    Follows the TRL OpenEnv integration pattern:
    1. Connect to env
    2. Generate completions via vLLM
    3. Step through env to collect rewards
    4. Return results with env_reward as extra field
    """
    all_prompt_ids = []
    all_completion_ids = []
    all_logprobs = []
    all_env_rewards = []
    all_steps_taken = []
    all_wasted = []

    # Rotate through tasks
    task_idx = 0

    for prompt in prompts:
        task = TASKS[task_idx % len(TASKS)]
        task_idx += 1

        # Connect to env
        env = PermitEnv(base_url=ENV_URL).sync()
        try:
            result = env.reset(task_name=task)
            obs = result.observation

            episode_prompt_ids = []
            episode_completion_ids = []
            episode_logprobs = []
            last_reward = 0.0
            steps = 0

            for turn in range(MAX_TURNS):
                if result.done:
                    break

                obs_dict = {
                    "budget_remaining": getattr(obs, "budget_remaining", 0),
                    "permits": getattr(obs, "permits", {}),
                    "available_actions": getattr(obs, "available_actions", []),
                    "last_action_error": getattr(obs, "last_action_error", None),
                }

                user_prompt = make_user_prompt(obs_dict, turn + 1)
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ]
                full_prompt = processing_class.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=False,
                )

                # Generate via vLLM
                vllm_result = request_vllm_completion(full_prompt, args, processing_class)
                episode_prompt_ids.extend(vllm_result["prompt_ids"])
                episode_completion_ids.extend(vllm_result["completion_ids"])
                episode_logprobs.extend(vllm_result["logprobs"])

                # Parse and step
                action = parse_action(vllm_result["text"])
                result = env.step(action)
                obs = result.observation
                last_reward = float(result.reward or 0.0)
                steps += 1

            all_prompt_ids.append(episode_prompt_ids)
            all_completion_ids.append(episode_completion_ids)
            all_logprobs.append(episode_logprobs)
            all_env_rewards.append(last_reward)
            all_steps_taken.append(steps)
            all_wasted.append(getattr(obs, "wasted_submissions", 0))

        finally:
            try:
                env.close()
            except Exception:
                pass

    return {
        "prompt_ids": all_prompt_ids,
        "completion_ids": all_completion_ids,
        "logprobs": all_logprobs,
        "env_reward": all_env_rewards,
        "steps_taken": all_steps_taken,
        "wasted_submissions": all_wasted,
    }


# ---------- Main ----------

def main():
    from trl import GRPOConfig, GRPOTrainer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    # Training dataset: repeated prompt (the rollout_func handles env interaction)
    dataset = Dataset.from_dict({
        "prompt": [
            "You are a permit-navigation agent. "
            "Read the permit DAG and issue actions to open a business."
        ] * 64
    })

    config = GRPOConfig(
        output_dir="./grpo_permit_output",
        use_vllm=True,
        vllm_mode="server",
        num_train_epochs=1,
        num_generations=4,
        max_completion_length=200,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        max_steps=100,  # proof-of-concept — increase for real training
        temperature=0.5,
        logging_steps=10,
        save_strategy="no",
    )

    trainer = GRPOTrainer(
        model=MODEL_ID,
        processing_class=tokenizer,
        reward_funcs=[
            reward_env_score,
            reward_efficiency,
            reward_no_waste,
        ],
        train_dataset=dataset,
        rollout_func=rollout_func,
        args=config,
    )

    print("Starting GRPO training with PermitPathfinder env reward...")
    print(f"  Model:     {MODEL_ID}")
    print(f"  Env:       {ENV_URL}")
    print(f"  vLLM:      {VLLM_URL}")
    print(f"  Max steps: {config.max_steps}")
    trainer.train()
    print("Training complete!")


if __name__ == "__main__":
    main()
