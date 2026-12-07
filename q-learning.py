import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

episodes = 6000
check_every = 500
test_episodes = 100
seeds = [1, 2, 3]

def choose_action(q, state, epsilon, rng):
    if rng.random() < epsilon:
        return rng.integers(4)
    best = np.flatnonzero(q[state] == q[state].max())
    return rng.choice(best)

def train(alpha, gamma, decay, seed):
    env = gym.make("FrozenLake-v1", is_slippery=True)
    test_env = gym.make("FrozenLake-v1", is_slippery=True)
    rng = np.random.default_rng(seed)
    test_rng = np.random.default_rng(seed + 1000)
    env.reset(seed=seed)
    test_env.reset(seed=seed + 1000)
    q = np.zeros((16, 4))
    epsilon = 1.0 if decay else 0.1
    scores = []
    for episode in range(1, episodes + 1):
        state, _ = env.reset()
        done = False
        while not done:
            action = choose_action(q, state, epsilon, rng)
            next_state, reward, terminated, truncated, _ = env.step(action)
            if terminated:
                target = reward
            else:
                target = reward + gamma * np.max(q[next_state])
            q[state, action] += alpha * (target - q[state, action])
            state = next_state
            done = terminated or truncated
        if decay:
            epsilon = max(0.01, epsilon * 0.999)
        if episode % check_every == 0:
            successes = 0
            for _ in range(test_episodes):
                test_state, _ = test_env.reset()
                done = False
                while not done:
                    action = choose_action(q, test_state, 0, test_rng)
                    test_state, reward, terminated, truncated, _ = test_env.step(action)
                    successes += reward
                    done = terminated or truncated
            scores.append(successes / test_episodes)
    env.close()
    test_env.close()
    return np.array(scores)

def experiment(alpha, gamma, decay):
    results = []
    for seed in seeds:
        results.append(train(alpha, gamma, decay, seed))
    return np.mean(results, axis=0)

settings = [
    ("Базовые параметры", 0.1, 0.99, True),
    ("alpha = 0.5", 0.5, 0.99, True),
    ("gamma = 0.8", 0.1, 0.8, True),
    ("epsilon = 0.1", 0.1, 0.99, False),
]
results = []
for name, alpha, gamma, decay in settings:
    print(f"Обучение: {name}", flush=True)
    scores = experiment(alpha, gamma, decay)
    results.append(scores)
    print(f"Доля успехов: {scores[-1]:.1%}")

checkpoints = np.arange(check_every, episodes + 1, check_every)
_, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)

titles = ["Скорость обучения", "Дисконтирование", "Исследование"]
base_labels = ["alpha = 0.1", "gamma = 0.99", "epsilon с затуханием"]
for i, ax in enumerate(axes):
    ax.plot(checkpoints, results[0], label=base_labels[i])
    ax.plot(checkpoints, results[i + 1], label=settings[i + 1][0])
    ax.set_title(titles[i])
    ax.set_xlabel("Эпизод обучения")
    ax.grid()
    ax.legend()

axes[0].set_ylabel("Доля успешных эпизодов")
axes[0].set_ylim(0, 1)
plt.suptitle("Q-learning в FrozenLake: сравнение параметров")
plt.tight_layout()
plt.savefig(Path(__file__).with_name("q_learning_graph.png"), dpi=150)
plt.show()
