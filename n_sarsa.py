import numpy as np

from environment.cliff import CliffEnv
from sarsa import epsilon_greedy_action


def train_n_sarsa(env: CliffEnv, n=1, num_episodes=500, alpha=0.5, gamma=1.0, epsilon=0.1, seed=None):
    # final Q-table-> 4 x 12 x 4
    # true terminal transition (cliff or goal) contributes no bootstrap val
    # at truncation (time limit) the rollout also ends, but return bootstraps from final nonterminal state S_T and its already selected action A_T, discounted by gamma^(# remaining rewards)

    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")

    rng = np.random.default_rng(seed)
    q_table = np.zeros((4, 12, 4), dtype=np.float64)
    episode_rewards = []

    for _ in range(num_episodes):
        state, _ = env.reset()
        action = epsilon_greedy_action(q_table, state, env.get_available_actions(), epsilon, rng)

        # states[t] = S_t, actions[t] = A_t, rewards[t] = R_t (rewards[0] is unused placeholder)
        states = [state]
        actions = [action]
        rewards = [0.0]

        T = np.inf          # index of the final state-> set once the rollout has ended
        truncated_end = False
        t = 0

        while True:
            if t < T:
                next_state, reward, terminated, truncated, _ = env.step(actions[t])
                states.append(next_state)
                rewards.append(float(reward))

                if terminated:
                    T = t + 1
                else:
                    # Nonterminal S_{t+1}: select A_{t+1} (needed for bootstrapping, also at truncation)
                    next_action = epsilon_greedy_action(
                        q_table, next_state, env.get_available_actions(), epsilon, rng
                    )
                    actions.append(next_action)
                    if truncated:
                        T = t + 1
                        truncated_end = True

            tau = t - n + 1  # time whose state-action estimate is updated
            if tau >= 0:
                horizon = int(min(tau + n, T))
                g = 0.0
                for i in range(tau + 1, horizon + 1):
                    g += gamma ** (i - tau - 1) * rewards[i]
                # Bootstrap unless the horizon is a true terminal state
                if horizon < T or truncated_end:
                    g += gamma ** (horizon - tau) * q_table[
                        states[horizon][0], states[horizon][1], actions[horizon]
                    ]

                s_tau, a_tau = states[tau], actions[tau]
                q_table[s_tau[0], s_tau[1], a_tau] += alpha * (
                    g - q_table[s_tau[0], s_tau[1], a_tau]
                )

            if tau == T - 1:
                break
            t += 1

        episode_rewards.append(float(np.sum(rewards)))

    return q_table, episode_rewards


def main():
    from n_sarsa_sarsa_lamda_plots import run_config, make_figures
    ns = [1, 2, 3]
    results = [run_config(train_n_sarsa, 3000 + 1000 * i, n=n) for i, n in enumerate(ns)]
    make_figures(results, [f"n-step SARSA, n={n}" for n in ns], "n-step SARSA", "nsarsa")


if __name__ == "__main__":
    main()
