import numpy as np
import matplotlib.pyplot as plt
means = np.array([2, 4, 1, 3, 0])
arms = len(means)
steps = 1000
epsilon = 0.1
np.random.seed(42)
def get_reward(action):
    return np.random.normal(means[action], 1)

def epsilon_greedy():
    counts = np.zeros(arms)
    estimates = np.zeros(arms)
    rewards = np.zeros(steps)
    for step in range(steps):
        if np.random.random() < epsilon:
            action = np.random.randint(arms)
        else:
            action = np.argmax(estimates)
        reward = get_reward(action)
        counts[action] += 1
        estimates[action] += (reward - estimates[action]) / counts[action]
        rewards[step] = reward
    return np.cumsum(rewards)

def ucb1():
    counts = np.zeros(arms)
    estimates = np.zeros(arms)
    rewards = np.zeros(steps)
    for step in range(steps):
        if step < arms:
            action = step
        else:
            bonus = np.sqrt(2 * np.log(step + 1) / counts)
            action = np.argmax(estimates + bonus)
        reward = get_reward(action)
        counts[action] += 1
        estimates[action] += (reward - estimates[action]) / counts[action]
        rewards[step] = reward
    return np.cumsum(rewards)

def thompson_sampling():
    counts = np.zeros(arms)
    reward_sums = np.zeros(arms)
    rewards = np.zeros(steps)
    for step in range(steps):
        posterior_means = reward_sums / (counts + 0.01)
        posterior_std = 1 / np.sqrt(counts + 0.01)
        samples = np.random.normal(posterior_means, posterior_std)
        action = np.argmax(samples)
        reward = get_reward(action)
        counts[action] += 1
        reward_sums[action] += reward
        rewards[step] = reward
    return np.cumsum(rewards)

epsilon_rewards = epsilon_greedy()
ucb_rewards = ucb1()
thompson_rewards = thompson_sampling()
print(f"Epsilon-greedy: {epsilon_rewards[-1]:.2f}")
print(f"UCB1: {ucb_rewards[-1]:.2f}")
print(f"Thompson Sampling: {thompson_rewards[-1]:.2f}")
plt.plot(epsilon_rewards, label="Epsilon-greedy")
plt.plot(ucb_rewards, label="UCB1")
plt.plot(thompson_rewards, label="Thompson Sampling")
plt.xlabel("Шаг")
plt.ylabel("Накопленная награда")
plt.title("Сравнение стратегий многорукого бандита")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("bandit_graph.png", dpi=150)
plt.show()
