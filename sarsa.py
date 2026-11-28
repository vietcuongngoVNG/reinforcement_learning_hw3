from environment.cliff import CliffEnv
import numpy as np


def get_available_actions_for_state(state):
    row, col = state
    actions = []
    if row < 3:   # 0: Up
        actions.append(0)
    if row > 0:   # 1: Down
        actions.append(1)
    if col > 0:   # 2: Left
        actions.append(2)
    if col < 11:  # 3: Right
        actions.append(3)
    return actions


def epsilon_greedy_action(q_table, state, available_actions, epsilon, rng):
    if rng.random() < epsilon:
        return int(rng.choice(available_actions))

    q_values = [q_table[state[0], state[1], a] for a in available_actions]
    max_q = np.max(q_values)
    # Break ties uniformly at random among available actions achieving max_q
    best_actions = [
        a for a, q in zip(available_actions, q_values) if np.isclose(q, max_q, rtol=0.0, atol=1e-12)
    ]
    return int(rng.choice(best_actions))


def train_sarsa(env: CliffEnv, num_episodes=500, alpha=0.5, gamma=1.0, epsilon=0.1, seed=None):
    rng = np.random.default_rng(seed)
    q_table = np.zeros((4, 12, 4), dtype=np.float64)
    episode_rewards = []

    for _ in range(num_episodes):
        state, _ = env.reset()
        avail_actions = env.get_available_actions()
        action = epsilon_greedy_action(q_table, state, avail_actions, epsilon, rng)

        total_reward = 0.0
        done = False

        while not done:
            next_state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated

            if terminated:
                # Terminal state (Cliff or Goal) has Q(S', A') = 0
                target = reward
                q_table[state[0], state[1], action] += alpha * (
                    target - q_table[state[0], state[1], action]
                )
            else:
                next_avail_actions = env.get_available_actions()
                next_action = epsilon_greedy_action(
                    q_table, next_state, next_avail_actions, epsilon, rng
                )
                target = reward + gamma * q_table[next_state[0], next_state[1], next_action]
                q_table[state[0], state[1], action] += alpha * (
                    target - q_table[state[0], state[1], action]
                )
                state = next_state
                action = next_action

        episode_rewards.append(total_reward)

    return q_table, episode_rewards