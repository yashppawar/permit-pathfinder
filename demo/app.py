"""
PermitPathfinder Interactive Demo — Gradio UI.

Lets a user (or hackathon judge) step through the permit DAG visually:
  - Pick a task tier
  - See the DAG with color-coded permit stages
  - Click action buttons to advance permits
  - Watch the reward curve update in real-time

Run locally:  python demo/app.py
Deploy:       push to a Gradio-SDK HF Space
"""

import sys
import os
import json

# Ensure parent dir is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from openai import OpenAI

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx

from server.permit_env_environment import PermitEnvironment, TASKS
from models import PermitAction

API_BASE_URL = os.getenv("API_BASE_URL", "https://api.groq.com/openai/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "llama-3.3-70b-versatile")
API_KEY = os.getenv("API_KEY") or os.getenv("HF_TOKEN")


# ---------- DAG layout helpers ----------

STAGE_COLORS = {
    "locked": "#9e9e9e",      # gray
    "available": "#42a5f5",   # blue
    "submitted": "#66bb6a",   # light green
    "approved": "#ffca28",    # yellow
    "paid": "#ffa726",        # orange
    "inspected": "#ab47bc",   # purple
    "issued": "#66bb6a",      # green
}


def build_dag(task_name: str):
    """Build a networkx DiGraph from the task's prerequisite structure."""
    G = nx.DiGraph()
    task = TASKS[task_name]
    for pid, cfg in task["permits"].items():
        G.add_node(pid)
        for dep in cfg["prereqs"]:
            G.add_edge(dep, pid)
    return G


def render_dag(permits: dict, task_name: str):
    """Render the permit DAG as a matplotlib figure with colored nodes."""
    G = build_dag(task_name)

    # Use a layered layout for DAGs
    try:
        pos = nx.nx_agraph.graphviz_layout(G, prog="dot")
    except Exception:
        # Fallback if graphviz not installed
        for layer, nodes in enumerate(nx.topological_generations(G)):
            for i, node in enumerate(nodes):
                G.nodes[node]["layer"] = layer
        pos = nx.multipartite_layout(G, subset_key="layer", align="horizontal")

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    # Node colors based on current stage
    node_colors = []
    for node in G.nodes():
        stage = permits.get(node, {}).get("stage", "locked")
        node_colors.append(STAGE_COLORS.get(stage, "#9e9e9e"))

    # Draw edges
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#555555",
                           arrows=True, arrowsize=20, width=2,
                           connectionstyle="arc3,rad=0.1")

    # Draw nodes
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                           node_size=2000, edgecolors="white", linewidths=2)

    # Labels with stage info
    labels = {}
    for node in G.nodes():
        stage = permits.get(node, {}).get("stage", "?")
        fee = permits.get(node, {}).get("fee", 0)
        short_name = node.replace("_", "\n")
        labels[node] = f"{short_name}\n({stage})\n${fee:.0f}"

    nx.draw_networkx_labels(G, pos, labels, ax=ax, font_size=7,
                            font_color="white", font_weight="bold")

    # Legend
    legend_items = [
        mpatches.Patch(color=STAGE_COLORS["locked"], label="Locked"),
        mpatches.Patch(color=STAGE_COLORS["available"], label="Available"),
        mpatches.Patch(color=STAGE_COLORS["approved"], label="Approved"),
        mpatches.Patch(color=STAGE_COLORS["paid"], label="Paid"),
        mpatches.Patch(color=STAGE_COLORS["issued"], label="Issued"),
    ]
    ax.legend(handles=legend_items, loc="upper left", fontsize=8,
              facecolor="#16213e", edgecolor="white", labelcolor="white")

    ax.set_title(f"Permit DAG — {task_name}", color="white", fontsize=14, pad=15)
    ax.axis("off")
    plt.tight_layout()
    return fig


def render_reward_curve(rewards: list):
    """Render the reward history as a line chart."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 3))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    if rewards:
        ax.plot(range(1, len(rewards) + 1), rewards, color="#42a5f5",
                linewidth=2, marker="o", markersize=4)
        ax.fill_between(range(1, len(rewards) + 1), rewards, alpha=0.2, color="#42a5f5")
        ax.set_ylim(-0.05, 1.05)
    else:
        ax.text(0.5, 0.5, "No steps yet", ha="center", va="center",
                color="white", fontsize=12, transform=ax.transAxes)
        ax.set_ylim(0, 1)

    ax.set_xlabel("Step", color="white", fontsize=10)
    ax.set_ylabel("Reward", color="white", fontsize=10)
    ax.set_title("Reward Curve", color="white", fontsize=12)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("#555555")
    ax.grid(True, alpha=0.2, color="white")
    plt.tight_layout()
    return fig


# ---------- Game state ----------

class GameState:
    def __init__(self):
        self.env = PermitEnvironment()
        self.rewards = []
        self.step_count = 0
        self.obs = None
        self.done = False

    def reset(self, task_name):
        self.env = PermitEnvironment()
        self.obs = self.env.reset(seed=42, task_name=task_name)
        self.rewards = [self.obs.reward]
        self.step_count = 0
        self.done = False
        return self

    def step(self, action_type, permit_id=None):
        if self.done:
            return self
        self.step_count += 1
        self.obs = self.env.step(PermitAction(
            action_type=action_type,
            permit_id=permit_id if permit_id else None,
        ))
        self.rewards.append(self.obs.reward)
        self.done = self.obs.done
        return self


# ---------- Gradio interface ----------

def reset_env(task_name, state):
    state = GameState()
    state.reset(task_name)
    obs = state.obs

    dag_fig = render_dag(obs.permits, task_name)
    reward_fig = render_reward_curve(state.rewards)
    permit_ids = list(obs.permits.keys())

    status = (
        f"Task: {obs.task_name} | "
        f"Budget: ${obs.budget_remaining:.2f} | "
        f"Step: {state.step_count} | "
        f"Reward: {obs.reward:.3f} | "
        f"Done: {obs.done}"
    )
    msg = obs.message

    return (
        dag_fig,
        reward_fig,
        status,
        msg,
        gr.update(choices=permit_ids, value=permit_ids[0] if permit_ids else None),
        state,
    )


def take_action(action_type, permit_id, state):
    if state is None or state.obs is None:
        return None, None, "Reset the environment first!", "", gr.update(), state

    if state.done:
        return (
            render_dag(state.obs.permits, state.obs.task_name),
            render_reward_curve(state.rewards),
            "Episode DONE! Click Reset to start a new one.",
            state.obs.message,
            gr.update(),
            state,
        )

    pid = permit_id if action_type in ("submit", "pay", "inspect", "query") else None
    state.step(action_type, pid)
    obs = state.obs

    dag_fig = render_dag(obs.permits, obs.task_name)
    reward_fig = render_reward_curve(state.rewards)

    error_str = f" | ERROR: {obs.last_action_error}" if obs.last_action_error else ""
    done_str = " | EPISODE COMPLETE!" if state.done else ""
    status = (
        f"Task: {obs.task_name} | "
        f"Budget: ${obs.budget_remaining:.2f} | "
        f"Step: {state.step_count} | "
        f"Reward: {obs.reward:.3f} | "
        f"Wasted: {obs.wasted_submissions}"
        f"{error_str}{done_str}"
    )

    if state.done:
        final_score = max(state.rewards) - 0.003 * state.step_count
        status += f" | FINAL SCORE: {max(0, final_score):.3f}"

    return dag_fig, reward_fig, status, obs.message, gr.update(), state


# ---------- Auto-solve with LLM ----------

def auto_solve(task_name, state):
    state = GameState()
    state.reset(task_name)
    obs = state.obs

    if not API_KEY:
        yield (
            render_dag(obs.permits, obs.task_name),
            render_reward_curve(state.rewards),
            "No API_KEY set — cannot auto-solve",
            "Set API_KEY env var",
            gr.update(),
            state,
        )
        return

    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    for step_i in range(1, 21):
        if state.done:
            break

        prompt = (
            f"Permits: {json.dumps(obs.permits)}\n"
            f"Budget: ${obs.budget_remaining:.2f}\n"
            f"Available: {obs.available_actions}\n"
            f"Error: {obs.last_action_error or 'none'}\n"
            'Reply with ONE JSON: {"action_type": "...", "permit_id": "..."}'
        )

        text = ""
        try:
            completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You navigate permits. Reply with ONE JSON action: "
                            '{"action_type": "submit|pay|inspect|query|list", "permit_id": "<id>"}'
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=100,
            )
            text = completion.choices[0].message.content.strip()
            lb, rb = text.find("{"), text.rfind("}")
            if lb != -1 and rb != -1:
                data = json.loads(text[lb : rb + 1])
                action_type = data.get("action_type", "list")
                permit_id = data.get("permit_id")
            else:
                action_type, permit_id = "list", None
        except Exception:
            action_type, permit_id = "list", None

        state.step(action_type, permit_id)
        obs = state.obs

        status = (
            f"Step {state.step_count} | {action_type}({permit_id or ''}) | "
            f"Reward: {obs.reward:.3f} | Budget: ${obs.budget_remaining:.2f}"
        )
        if state.done:
            final_score = max(state.rewards) - 0.003 * state.step_count
            status += f" | DONE! Score: {max(0, final_score):.3f}"

        yield (
            render_dag(obs.permits, obs.task_name),
            render_reward_curve(state.rewards),
            status,
            f"LLM said: {text or action_type}",
            gr.update(),
            state,
        )

    if not state.done:
        yield (
            render_dag(obs.permits, obs.task_name),
            render_reward_curve(state.rewards),
            "Max steps reached",
            obs.message,
            gr.update(),
            state,
        )


# ---------- Build UI ----------

def create_app():
    with gr.Blocks(
        title="PermitPathfinder Demo",
        theme=gr.themes.Base(primary_hue="blue", neutral_hue="slate"),
        css="""
        .gradio-container { max-width: 1200px !important; }
        .status-bar { font-family: monospace; font-size: 14px; }
        """
    ) as app:
        state = gr.State(GameState())

        gr.Markdown("""
        # PermitPathfinder Interactive Demo
        > Navigate a municipal permitting DAG to open a business.
        > Each permit must be **submitted** -> **paid** -> **inspected** to be **issued**.
        > Prerequisites must be issued before dependent permits become available.
        """)

        with gr.Row():
            task_dropdown = gr.Dropdown(
                choices=list(TASKS.keys()),
                value="easy_foodtruck",
                label="Task Tier",
                scale=2,
            )
            reset_btn = gr.Button("Reset Environment", variant="primary", scale=1)

        status_text = gr.Textbox(label="Status", interactive=False, elem_classes=["status-bar"])
        message_text = gr.Textbox(label="Last Action Result", interactive=False, lines=2)

        with gr.Row():
            dag_plot = gr.Plot(label="Permit DAG")
            reward_plot = gr.Plot(label="Reward Curve")

        gr.Markdown("### Actions")
        with gr.Row():
            permit_dropdown = gr.Dropdown(
                choices=[],
                label="Target Permit",
                scale=2,
            )

        with gr.Row():
            list_btn = gr.Button("List", variant="secondary")
            query_btn = gr.Button("Query", variant="secondary")
            submit_btn = gr.Button("Submit", variant="primary")
            pay_btn = gr.Button("Pay", variant="primary")
            inspect_btn = gr.Button("Inspect", variant="primary")

        gr.Markdown("### Auto-Solve")
        auto_btn = gr.Button("Run LLM Agent", variant="stop")

        # Wire up events
        outputs = [dag_plot, reward_plot, status_text, message_text, permit_dropdown, state]

        reset_btn.click(
            reset_env,
            inputs=[task_dropdown, state],
            outputs=outputs,
        )

        for btn, action in [
            (list_btn, "list"),
            (query_btn, "query"),
            (submit_btn, "submit"),
            (pay_btn, "pay"),
            (inspect_btn, "inspect"),
        ]:
            btn.click(
                take_action,
                inputs=[gr.State(action), permit_dropdown, state],
                outputs=outputs,
            )

        auto_btn.click(
            auto_solve,
            inputs=[task_dropdown, state],
            outputs=outputs,
        )

    return app


if __name__ == "__main__":
    app = create_app()
    app.launch(server_name="0.0.0.0", server_port=7860)
