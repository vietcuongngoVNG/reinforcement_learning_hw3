import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from environment.cliff import CliffEnv
from sarsa import get_available_actions_for_state
from run_experiment import (
    ACTION_DELTAS, START_STATE, GOAL_STATE, CLIFF_STATES, extract_greedy_path,
)

SHOW = os.environ.get("MPLBACKEND", "").lower() != "agg"  # display figures unless headless
NUM_RUNS = 100
NUM_EPISODES = 500
ALPHA, GAMMA, EPSILON = 0.5, 1.0, 0.1
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]
ARROWS = {0: "↑", 1: "↓", 2: "←", 3: "→"}  # Up, Down, Left, Right (row 3 drawn on top)


def run_config(train_fn, base_seed, **kwargs):
    # 100 independent runs of one configuration, each starting from a zero Q-table
    env = CliffEnv()
    qs = np.zeros((NUM_RUNS, 4, 12, 4))
    rs = np.zeros((NUM_RUNS, NUM_EPISODES))
    for run in range(NUM_RUNS):
        q, r = train_fn(env, num_episodes=NUM_EPISODES, alpha=ALPHA, gamma=GAMMA,
                        epsilon=EPSILON, seed=base_seed + run, **kwargs)
        qs[run], rs[run] = q, r
    env.close()
    return qs.mean(axis=0), rs.mean(axis=0)  # means only


def _cell_color(state):
    if state == START_STATE:
        return "#d0e8ff"
    if state == GOAL_STATE:
        return "#c8f7c5"
    if state in CLIFF_STATES:
        return "#4a4a4a"
    return "#ffffff"


def _setup_grid_axis(ax):
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(0.5, 12, 1))
    ax.set_xticklabels(range(12), fontsize=7)
    ax.set_yticks(np.arange(0.5, 4, 1))
    ax.set_yticklabels(range(4), fontsize=7)
    ax.set_xlabel("Column (x - 1)", fontsize=8)
    ax.set_ylabel("Row (height - 2 - y)", fontsize=8)


def draw_path_panel(ax, q_table, title):
    _setup_grid_axis(ax)
    for r in range(4):
        for c in range(12):
            s = (r, c)
            ax.add_patch(patches.Rectangle((c, r), 1, 1, lw=1, ec="#888888", fc=_cell_color(s)))
            label = "S" if s == START_STATE else "G" if s == GOAL_STATE else "CLIFF" if s in CLIFF_STATES else ""
            if label:
                ax.text(c + .5, r + .5, label, ha="center", va="center", zorder=2, fontweight="bold",
                        fontsize=6 if label == "CLIFF" else 10, color="white" if s in CLIFF_STATES else "black")
    states, actions, outcome = extract_greedy_path(q_table)
    for (r, c), a in zip(states[:-1], actions):
        dr, dc = ACTION_DELTAS[a]
        ax.annotate("", xy=(c + .5 + dc * .72, r + .5 + dr * .72), xytext=(c + .5, r + .5), zorder=4,
                    arrowprops=dict(arrowstyle="->", color="#d62728", lw=2, mutation_scale=12))
    ax.set_title(f"{title}\n{outcome} ({len(actions)} steps)", fontsize=9, fontweight="bold")


def draw_q_panel(ax, q_table, title):
    _setup_grid_axis(ax)
    offsets = {0: (0, .30), 1: (0, -.30), 2: (-.31, 0), 3: (.31, 0)}
    for r in range(4):
        for c in range(12):
            s = (r, c)
            ax.add_patch(patches.Rectangle((c, r), 1, 1, lw=1, ec="#888888", fc=_cell_color(s)))
            if s in CLIFF_STATES or s == GOAL_STATE:
                ax.text(c + .5, r + .5, "CLIFF" if s in CLIFF_STATES else "GOAL", ha="center", va="center",
                        fontsize=6, fontweight="bold", color="white" if s in CLIFF_STATES else "black")
                continue
            avail = set(get_available_actions_for_state(s))
            for a, (ox, oy) in offsets.items():
                txt = f"{ARROWS[a]}{q_table[r, c, a]:.2f}" if a in avail else f"{ARROWS[a]}n/a"
                ax.text(c + .5 + ox, r + .5 + oy, txt, ha="center", va="center", fontsize=4.6,
                        color="black" if a in avail else "#999999")
            if s == START_STATE:
                ax.text(c + .5, r + .5, "S", ha="center", va="center", fontsize=7, fontweight="bold", color="#1f77b4")
    ax.set_title(title, fontsize=9, fontweight="bold")


def make_figures(results, labels, family, prefix, output_dir="results"):
    # results: list of (mean_q, mean_rewards); labels: list of config labels (3 each)
    os.makedirs(output_dir, exist_ok=True)
    runs = f"{NUM_RUNS} runs"
    # keep the aggregated means so that numbers in the write-up can be computed exactly
    np.savez(os.path.join(output_dir, f"{prefix}_means.npz"),
             q_tables=np.array([q for q, _ in results]), rewards=np.array([r for _, r in results]),
             labels=np.array(labels))

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for (q, rew), lab, col in zip(results, labels, COLORS):
        ax.plot(np.arange(1, len(rew) + 1), rew, label=lab, color=col, lw=1.5)
    ax.set_xlabel("Episodes")
    ax.set_ylabel("Mean sum of rewards during episode")
    ax.set_title(f"{family}: mean total reward per episode ({runs}, unsmoothed)", fontweight="bold")
    ax.set_ylim(-100, 0)
    ax.grid(True, ls="--", alpha=.5)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_reward_curves.png"), dpi=200)
    figs = [fig]

    fig, axes = plt.subplots(3, 1, figsize=(10, 11))
    for ax, (q, _), lab in zip(axes, results, labels):
        draw_path_panel(ax, q, f"{lab} - greedy path from mean final Q-table ({runs})")
    fig.suptitle(f"{family}: greedy paths", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_greedy_paths.png"), dpi=200)
    figs.append(fig)

    fig, axes = plt.subplots(3, 1, figsize=(14, 14))
    for ax, (q, _), lab in zip(axes, results, labels):
        draw_q_panel(ax, q, f"{lab} - mean final Q-values ({runs})")
    fig.suptitle(f"{family}: mean final Q-tables (arrows = action direction; grey = unavailable)",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_q_tables.png"), dpi=200)
    figs.append(fig)
    if SHOW:
        plt.show()
    for f in figs:
        plt.close(f)
