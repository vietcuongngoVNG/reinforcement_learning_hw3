import numpy as np

from environment.cliff import CliffEnv
from sarsa import epsilon_greedy_action

NUM_ROWS, NUM_COLS, NUM_ACTIONS = 4, 12, 4
NUM_FEATURES = NUM_ROWS * NUM_COLS * NUM_ACTIONS


def feature_vector(state, action):
    # one hot feature x(s, a) -> weight vector w is then a flattened tabular q function
    x = np.zeros(NUM_FEATURES, dtype=np.float64)
    x[(state[0] * NUM_COLS + state[1]) * NUM_ACTIONS + action] = 1.0
    return x


def train_sarsa_lambda(env: CliffEnv, lam=0.9, num_episodes=500, alpha=0.5, gamma=1.0, epsilon=0.1, seed=None):
    # true online Sarsa(lambda) (like sutton & barto page 307) with one hot state-action features
    # returns final q table (shape 4 x 12 x 4) + the total reward of every episode
    # true terminal: x' = 0, so Q' = 0 (no bootstrap value)
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1]")

    rng = np.random.default_rng(seed)
    w = np.zeros(NUM_FEATURES, dtype=np.float64)
    episode_rewards = []

    for _ in range(num_episodes):
        state, _ = env.reset()
        q_table = w.reshape(NUM_ROWS, NUM_COLS, NUM_ACTIONS)  # view on w (always up to date)
        action = epsilon_greedy_action(q_table, state, env.get_available_actions(), epsilon, rng)
        x = feature_vector(state, action)
        z = np.zeros(NUM_FEATURES, dtype=np.float64)  # reset trace at episode start
        q_old = 0.0                                   # reset q_old at episode start

        total_reward = 0.0
        done = False

        while not done:
            next_state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            done = terminated or truncated

            if terminated:
                x_next = np.zeros(NUM_FEATURES, dtype=np.float64)  # x(terminal, .) = 0
                next_action = None
            else:
                next_action = epsilon_greedy_action(
                    q_table, next_state, env.get_available_actions(), epsilon, rng
                )
                x_next = feature_vector(next_state, next_action)

            q = w @ x
            q_next = w @ x_next
            delta = reward + gamma * q_next - q
            # dutch trace:
            z = gamma * lam * z + (1.0 - alpha * gamma * lam * (z @ x)) * x
            w += alpha * (delta + q - q_old) * z - alpha * (q - q_old) * x
            q_old = q_next
            x = x_next
            action = next_action

        episode_rewards.append(float(total_reward))

    return w.reshape(NUM_ROWS, NUM_COLS, NUM_ACTIONS).copy(), episode_rewards


def main():
    from n_sarsa_sarsa_lamda_plots import run_config, make_figures
    lams = [0.0, 0.5, 0.9]
    results = [run_config(train_sarsa_lambda, 7000 + 1000 * i, lam=l) for i, l in enumerate(lams)]
    make_figures(results, [f"True online SARSA(lambda), lambda={l}" for l in lams],
                 "True online SARSA(lambda)", "sarsa_lambda")


if __name__ == "__main__":
    main()
