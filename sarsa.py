import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

episodes = 5000
alpha = 0.5
gamma = 1.0
epsilon = 0.1
seed = 42

def choose_action(q, state, rng):
    if rng.random() < epsilon:
        return rng.integers(4)
    best = np.flatnonzero(q[state] == q[state].max())
    return rng.choice(best)

def train(method):
    env = gym.make("CliffWalking-v1", is_slippery=False)
    rng = np.random.default_rng(seed)
    q = np.zeros((env.observation_space.n, env.action_space.n))
    for _ in range(episodes):
        state, _ = env.reset()
        action = choose_action(q, state, rng)
        for _ in range(1000):
            next_state, reward, terminated, truncated, _ = env.step(action)
            if terminated:
                target = reward
            else:
                next_action = choose_action(q, next_state, rng)
                if method == "SARSA":
                    target = reward + gamma * q[next_state, next_action]
                else:
                    target = reward + gamma * np.max(q[next_state])
            q[state, action] += alpha * (target - q[state, action])
            if terminated or truncated:
                break
            state = next_state
            action = next_action
    env.close()
    return q

def get_path(q):
    env = gym.make("CliffWalking-v1", is_slippery=False)
    state, _ = env.reset()
    path = [state]
    for _ in range(100):
        action = np.argmax(q[state])
        state, _, terminated, truncated, _ = env.step(action)
        path.append(state)
        if terminated or truncated:
            break
    env.close()
    return path, terminated

def draw_path(ax, path, title):
    field = np.zeros((4, 12))
    field[3, 1:11] = 1
    ax.imshow(field, cmap="Greys", vmin=0, vmax=1)
    rows = [state // 12 for state in path]
    columns = [state % 12 for state in path]
    ax.plot(columns, rows, "o-", color="tab:blue", linewidth=2)
    ax.text(0, 3, "S", ha="center", va="center", color="red", weight="bold")
    ax.text(11, 3, "G", ha="center", va="center", color="green", weight="bold")
    ax.set_xticks(np.arange(-0.5, 12, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax.grid(which="minor", color="gray")
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    ax.set_title(title)

q_learning = train("Q-learning")
sarsa = train("SARSA")
q_path, q_success = get_path(q_learning)
sarsa_path, sarsa_success = get_path(sarsa)

print(f"Q-learning: {'цель достигнута' if q_success else 'цель не достигнута'}")
print(f"SARSA: {'цель достигнута' if sarsa_success else 'цель не достигнута'}")

fig, axes = plt.subplots(2, 1, figsize=(12, 6))
draw_path(axes[0], q_path, "Q-learning")
draw_path(axes[1], sarsa_path, "SARSA")
fig.suptitle("Сравнение маршрутов в CliffWalking")
plt.tight_layout()
plt.show()
