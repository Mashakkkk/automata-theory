import gymnasium as gym
from gymnasium import spaces

class GameEnv(gym.Env):
    def __init__(self):
        self.size = 6
        self.goal = self.size - 1
        self.max_steps = 15
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Discrete(self.size)
        self.position = 0
        self.steps = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.position = 0
        self.steps = 0
        return self.position, {}

    def step(self, action):
        if action == 0:
            self.position = max(0, self.position - 1)
        else:
            self.position = min(self.size - 1, self.position + 1)
        self.steps += 1
        terminated = self.position == self.goal
        truncated = self.steps >= self.max_steps and not terminated
        if terminated:
            reward = 10
        else:
            reward = -1
        return self.position, reward, terminated, truncated, {}

    def render(self):
        field = ["."] * self.size
        field[self.goal] = "G"
        field[self.position] = "A"
        print(" ".join(field))

env = GameEnv()
episodes = 5
print("Обозначения: A - агент, G - цель, . - пустая клетка")
print("Действия: 0 - влево, 1 - вправо")

for episode in range(1, episodes + 1):
    state, info = env.reset()
    terminated = False
    truncated = False
    score = 0
    print(f"\nЭпизод {episode}")
    env.render()
    while not terminated and not truncated:
        action = env.action_space.sample()
        state, reward, terminated, truncated, info = env.step(action)
        score += reward
        direction = "влево" if action == 0 else "вправо"
        print(f"Действие: {direction}, награда: {reward}")
        env.render()
    if terminated:
        print("Агент достиг цели.")
    else:
        print("Достигнуто максимальное количество шагов.")
    print(f"Количество шагов: {env.steps}")
    print(f"Общая награда: {score}")
env.close()
