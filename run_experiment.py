# AI-generated plot/result generation

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from environment.cliff import CliffEnv
from sarsa import train_sarsa, get_available_actions_for_state
from q_learning import train_q_learning

ACTION_NAMES = {0: "Up", 1: "Down", 2: "Left", 3: "Right"}
ACTION_DELTAS = {
    0: (1, 0),   # Up: row + 1
    1: (-1, 0),  # Down: row - 1
    2: (0, -1),  # Left: col - 1
    3: (0, 1),   # Right: col + 1
}

START_STATE = (0, 0)
GOAL_STATE = (0, 11)
CLIFF_STATES = {(0, c) for c in range(1, 11)}


def format_and_save_q_table(q_table, title, filename, output_dir):
    rows = []
    # Display top row (row=3) down to bottom row (row=0) to match grid layout
    for r in range(3, -1, -1):
        for c in range(12):
            state = (r, c)
            if state == START_STATE:
                cell_type = "START"
            elif state == GOAL_STATE:
                cell_type = "GOAL (Terminal)"
            elif state in CLIFF_STATES:
                cell_type = "CLIFF (Terminal)"
            else:
                cell_type = "Normal"

            avail = set(get_available_actions_for_state(state))
            row_dict = {"State (row, col)": f"({r}, {c})", "Cell Type": cell_type}

            for a in range(4):
                col_name = f"{ACTION_NAMES[a]} ({a})"
                if state in CLIFF_STATES or state == GOAL_STATE:
                    row_dict[col_name] = "TERMINAL"
                elif a not in avail:
                    row_dict[col_name] = "N/A"
                else:
                    row_dict[col_name] = f"{q_table[r, c, a]:.2f}"
            rows.append(row_dict)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(output_dir, f"{filename}.csv")
    txt_path = os.path.join(output_dir, f"{filename}.txt")

    df.to_csv(csv_path, index=False)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"=== {title} ===\n\n")
        f.write(df.to_string(index=False))
        f.write("\n")

    print(f"\n--- {title} ---")
    print(df.to_string(index=False))


def extract_greedy_path(q_table, max_steps=100):
    """
    Follows the greedy policy deterministically from START_STATE.
    - Restricts choices to available actions.
    - Breaks ties consistently by choosing the smallest available action index.
    - Stops at GOAL, CLIFF, a repeated state, or max_steps.
    """
    state = START_STATE
    visited = {state}
    path_states = [state]
    path_actions = []

    for _ in range(max_steps):
        if state == GOAL_STATE:
            return path_states, path_actions, "Reached Goal"
        if state in CLIFF_STATES:
            return path_states, path_actions, "Fell into Cliff"

        avail_actions = get_available_actions_for_state(state)
        # Smallest index wins ties automatically because avail_actions is sorted [0, 1, 2, 3]
        best_action = max(avail_actions, key=lambda a: q_table[state[0], state[1], a])

        dr, dc = ACTION_DELTAS[best_action]
        next_state = (state[0] + dr, state[1] + dc)

        path_actions.append(best_action)
        path_states.append(next_state)

        if next_state == GOAL_STATE:
            return path_states, path_actions, "Reached Goal"
        if next_state in CLIFF_STATES:
            return path_states, path_actions, "Fell into Cliff"
        if next_state in visited:
            return path_states, path_actions, "Stopped (Repeated State / Loop)"

        visited.add(next_state)
        state = next_state

    return path_states, path_actions, "Stopped (Max Steps)"


def plot_greedy_path(q_table, title, filename, output_dir):
    path_states, path_actions, outcome = extract_greedy_path(q_table)

    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4)
    ax.set_aspect("equal")

    # Draw grid cells
    for r in range(4):
        for c in range(12):
            state = (r, c)
            if state == START_STATE:
                facecolor = "#d0e8ff"
                label = "S"
            elif state == GOAL_STATE:
                facecolor = "#c8f7c5"
                label = "G"
            elif state in CLIFF_STATES:
                facecolor = "#4a4a4a"
                label = "CLIFF"
            else:
                facecolor = "#ffffff"
                label = ""

            rect = patches.Rectangle(
                (c, r), 1, 1, linewidth=1.2, edgecolor="#888888", facecolor=facecolor
            )
            ax.add_patch(rect)

            if label:
                text_color = "white" if state in CLIFF_STATES else "black"
                ax.text(
                    c + 0.5,
                    r + 0.5,
                    label,
                    ha="center",
                    va="center",
                    fontsize=10 if label == "CLIFF" else 13,
                    fontweight="bold",
                    color=text_color,
                    zorder=2,
                )

    # Draw arrows for actions along the extracted greedy path
    for (r, c), action in zip(path_states[:-1], path_actions):
        dr, dc = ACTION_DELTAS[action]
        start_x, start_y = c + 0.5, r + 0.5
        dx, dy = dc * 0.72, dr * 0.72

        ax.annotate(
            "",
            xy=(start_x + dx, start_y + dy),
            xytext=(start_x, start_y),
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=2.5, mutation_scale=16),
            zorder=4,
        )

    ax.set_xticks(np.arange(0.5, 12, 1))
    ax.set_xticklabels([str(c) for c in range(12)])
    ax.set_yticks(np.arange(0.5, 4, 1))
    ax.set_yticklabels([str(r) for r in range(4)])
    ax.set_xlabel("Column (x - 1)")
    ax.set_ylabel("Row (height - 2 - y)")
    ax.set_title(f"{title}\nOutcome: {outcome} (Steps: {len(path_actions)})", fontsize=12, fontweight="bold")

    plt.tight_layout()
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_reward_comparison(sarsa_curve, q_curve, stat_label, filename, output_dir, smooth_window=None):
    episodes = np.arange(1, len(sarsa_curve) + 1)

    if smooth_window and smooth_window > 1:
        kernel = np.ones(smooth_window) / smooth_window
        sarsa_plot = np.convolve(sarsa_curve, kernel, mode="valid")
        q_plot = np.convolve(q_curve, kernel, mode="valid")
        ep_plot = episodes[smooth_window - 1 :]
        smooth_note = f" (Moving average over {smooth_window} episodes)"
    else:
        sarsa_plot = sarsa_curve
        q_plot = q_curve
        ep_plot = episodes
        smooth_note = " (Raw / Unsmoothed)"

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(ep_plot, sarsa_plot, label="SARSA", color="#1f77b4", linewidth=1.8)
    ax.plot(ep_plot, q_plot, label="Q-learning", color="#d62728", linewidth=1.8)

    ax.set_xlabel("Episodes", fontsize=11)
    ax.set_ylabel(f"{stat_label} Sum of Rewards During Episode", fontsize=11)
    ax.set_title(
        f"SARSA vs. Q-learning: {stat_label} Total Reward per Episode{smooth_note}",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_ylim(-100, 0)  # Matches Sutton & Barto p. 132 y-axis scale
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", fontsize=11)

    plt.tight_layout()
    save_path = os.path.join(output_dir, filename)
    plt.savefig(save_path, dpi=200)
    plt.close(fig)


def main():
    num_runs = 100
    num_episodes = 500
    alpha = 0.5
    gamma = 1.0
    epsilon = 0.1

    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)

    print(f"Running {num_runs} independent runs ({num_episodes} episodes each) per algorithm...")

    sarsa_q_tables = np.zeros((num_runs, 4, 12, 4), dtype=np.float64)
    qlearn_q_tables = np.zeros((num_runs, 4, 12, 4), dtype=np.float64)

    sarsa_rewards = np.zeros((num_runs, num_episodes), dtype=np.float64)
    qlearn_rewards = np.zeros((num_runs, num_episodes), dtype=np.float64)

    env = CliffEnv()

    for run in range(num_runs):
        q_s, r_s = train_sarsa(
            env,
            num_episodes=num_episodes,
            alpha=alpha,
            gamma=gamma,
            epsilon=epsilon,
            seed=1000 + run,
        )
        sarsa_q_tables[run] = q_s
        sarsa_rewards[run] = r_s

        q_q, r_q = train_q_learning(
            env,
            num_episodes=num_episodes,
            alpha=alpha,
            gamma=gamma,
            epsilon=epsilon,
            seed=2000 + run,
        )
        qlearn_q_tables[run] = q_q
        qlearn_rewards[run] = r_q

    env.close()

    # Aggregate Q-tables across runs (full precision)
    sarsa_mean_q = np.mean(sarsa_q_tables, axis=0)
    sarsa_median_q = np.median(sarsa_q_tables, axis=0)
    qlearn_mean_q = np.mean(qlearn_q_tables, axis=0)
    qlearn_median_q = np.median(qlearn_q_tables, axis=0)

    # Display and save the 4 Q-tables (rounded to 2 decimal places for display)
    format_and_save_q_table(sarsa_mean_q, f"SARSA Mean Q-Table ({num_runs} runs)", "sarsa_mean_q_table", output_dir)
    format_and_save_q_table(qlearn_mean_q, f"Q-learning Mean Q-Table ({num_runs} runs)", "qlearning_mean_q_table", output_dir)
    format_and_save_q_table(sarsa_median_q, f"SARSA Median Q-Table ({num_runs} runs)", "sarsa_median_q_table", output_dir)
    format_and_save_q_table(qlearn_median_q, f"Q-learning Median Q-Table ({num_runs} runs)", "qlearning_median_q_table", output_dir)

    # Aggregate episode rewards across runs
    sarsa_mean_rewards = np.mean(sarsa_rewards, axis=0)
    qlearn_mean_rewards = np.mean(qlearn_rewards, axis=0)
    sarsa_median_rewards = np.median(sarsa_rewards, axis=0)
    qlearn_median_rewards = np.median(qlearn_rewards, axis=0)

    # Generate and save the 6 required plots
    # 1. Greedy path from SARSA mean Q-table
    plot_greedy_path(
        sarsa_mean_q,
        f"Greedy Path — SARSA Mean Q-Table ({num_runs} runs)",
        "1_sarsa_mean_greedy_path.png",
        output_dir,
    )
    # 2. Greedy path from Q-learning mean Q-table
    plot_greedy_path(
        qlearn_mean_q,
        f"Greedy Path — Q-learning Mean Q-Table ({num_runs} runs)",
        "2_qlearning_mean_greedy_path.png",
        output_dir,
    )
    # 3. Comparison line plot: Mean total rewards per episode
    plot_reward_comparison(
        sarsa_mean_rewards,
        qlearn_mean_rewards,
        stat_label="Mean",
        filename="3_reward_comparison_mean.png",
        output_dir=output_dir,
        smooth_window=None,  # Set e.g. smooth_window=10 if smoothing is desired
    )
    # 4. Greedy path from SARSA median Q-table
    plot_greedy_path(
        sarsa_median_q,
        f"Greedy Path — SARSA Median Q-Table ({num_runs} runs)",
        "4_sarsa_median_greedy_path.png",
        output_dir,
    )
    # 5. Greedy path from Q-learning median Q-table
    plot_greedy_path(
        qlearn_median_q,
        f"Greedy Path — Q-learning Median Q-Table ({num_runs} runs)",
        "5_qlearning_median_greedy_path.png",
        output_dir,
    )
    # 6. Comparison line plot: Median total rewards per episode
    plot_reward_comparison(
        sarsa_median_rewards,
        qlearn_median_rewards,
        stat_label="Median",
        filename="6_reward_comparison_median.png",
        output_dir=output_dir,
        smooth_window=None,
    )

    print(f"\nAll 4 Q-tables and 6 plots saved to '{output_dir}/'.")


if __name__ == "__main__":
    main()