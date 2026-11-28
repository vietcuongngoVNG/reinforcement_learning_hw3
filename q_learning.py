from environment.cliff import CliffEnv
import numpy as np
from sarsa import epsilon_greedy_action


def train_q_learning(env: CliffEnv, num_episodes=500, alpha=0.5, gamma=1.0, epsilon=0.1, seed=None):
    rng = np.random.default_rng(seed)
    q_table = np.zeros((4, 12, 4), dtype=np.float64)
    episode_rewards = [] # list of float (total reward per episode)

    for _ in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0.0
        done = False

        while not done:
            avail_actions = env.get_available_actions()
            action = epsilon_greedy_action(q_table, state, avail_actions, epsilon, rng)

            next_state, reward, terminated, truncated, _ = env.step(action) # terminated if cliff or target
            total_reward += reward
            done = terminated or truncated

            if terminated:
                # Terminal state (Cliff or Goal) has max_a Q(S', a) = 0
                target = reward
            else:
                next_avail_actions = env.get_available_actions()
                max_next_q = max(
                    q_table[next_state[0], next_state[1], a] for a in next_avail_actions
                )
                target = reward + gamma * max_next_q

            q_table[state[0], state[1], action] += alpha * (
                target - q_table[state[0], state[1], action]
            )
            state = next_state

        episode_rewards.append(total_reward)

    return q_table, episode_rewards