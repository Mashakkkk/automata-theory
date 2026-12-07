import numpy as np

rows = 2
columns = 3
states = rows * columns
actions = 4
goal = 5
discount = 0.9
epsilon = 0.001
moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
symbols = ["В", "Н", "Л", "П"]

transition = np.zeros((states, actions, states))
reward = np.zeros((states, actions, states))

for state in range(states):
    for action in range(actions):
        if state == goal:
            transition[state, action, state] = 1
            continue
        row = state // columns
        column = state % columns
        new_row = row + moves[action][0]
        new_column = column + moves[action][1]

        if 0 <= new_row < rows and 0 <= new_column < columns:
            next_state = new_row * columns + new_column
        else:
            next_state = state
        transition[state, action, next_state] = 1
        reward[state, action, next_state] = 10 if next_state == goal else -1

def bellman(state, values):
    return np.sum(transition[state] * (reward[state] + discount * values), axis=1,)

def value_iteration():
    values = np.zeros(states)
    while True:
        new_values = values.copy()
        for state in range(states - 1):
            new_values[state] = np.max(bellman(state, values))
        if np.max(np.abs(new_values - values)) < epsilon:
            values = new_values
            break
        values = new_values
    policy = np.full(states, -1)
    for state in range(states - 1):
        policy[state] = np.argmax(bellman(state, values))
    return values, policy

def policy_iteration():
    policy = np.zeros(states, dtype=int)
    values = np.zeros(states)
    while True:
        while True:
            new_values = values.copy()
            for state in range(states - 1):
                action = policy[state]
                new_values[state] = bellman(state, values)[action]
            if np.max(np.abs(new_values - values)) < epsilon:
                values = new_values
                break
            values = new_values
        stable = True
        for state in range(states - 1):
            new_action = np.argmax(bellman(state, values))
            if new_action != policy[state]:
                stable = False
            policy[state] = new_action
        if stable:
            break
    policy[goal] = -1
    return values, policy

def print_result(name, values, policy):
    print(f"\n{name}")
    for row in range(rows):
        for column in range(columns):
            state = row * columns + column
            print(f"{values[state]:6.2f}", end=" ")
        print()
    for row in range(rows):
        for column in range(columns):
            state = row * columns + column
            symbol = "G" if state == goal else symbols[policy[state]]
            print(f"  {symbol}  ", end=" ")
        print()
values_1, policy_1 = value_iteration()
values_2, policy_2 = policy_iteration()

print("Матрицы переходов и наград:", transition.shape)
print("В - вверх, Н - вниз, Л - влево, П - вправо, G - цель")
print_result("Итерация ценностей", values_1, policy_1)
print_result("Итерация политики", values_2, policy_2)
