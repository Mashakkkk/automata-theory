import numpy as np

states = ["Коридор", "Лаборатория", "Склад", "Мастерская", "Зарядная станция",]
matrix = np.array([
    [0.10, 0.25, 0.25, 0.20, 0.20],
    [0.60, 0.40, 0.00, 0.00, 0.00],
    [0.50, 0.00, 0.40, 0.10, 0.00],
    [0.50, 0.00, 0.10, 0.30, 0.10],
    [0.40, 0.00, 0.00, 0.00, 0.60]])

def simulate(matrix, start_state, steps):
    current_state = start_state
    trajectory = [current_state]
    for _ in range(steps):
        current_state = np.random.choice(
            len(states),
            p=matrix[current_state],)
        trajectory.append(current_state)
    return trajectory

print("Состояния робота:")
for number, state in enumerate(states):
    print(f"{number} - {state}")

start_state = int(input("\nВведите номер начального состояния: "))
steps = int(input("Введите количество шагов: "))

trajectory = simulate(matrix, start_state, steps)
print("\nТраектория:")
print(" -> ".join(states[state] for state in trajectory[:20]))

counts = np.bincount(trajectory, minlength=len(states))
distribution = counts/len(trajectory)
print("\nЭмпирическое стационарное распределение:")
for state, count, probability in zip(states, counts, distribution):
    print(
        f"{state}: {count} посещений, "
        f"вероятность {probability:.4f}")