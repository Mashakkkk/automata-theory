room = [
    ["C", ".", "$", "."],
    [".", "$", ".", "$"],
    ["$", ".", "$", "."]]

charger_position = (0, 0)
cleaning_cost = 5
max_battery = 100
reserve_charge = 5

def print_room(robot_position):
    for row in range(len(room)):
        line = ""
        for column in range(len(room[row])):
            if (row, column) == robot_position:
                line += "R "
            else:
                line += room[row][column] + " "
        print(line)

def find_dirty_cells():
    dirty_cells = []
    for row in range(len(room)):
        for column in range(len(room[row])):
            if room[row][column] == "$":
                dirty_cells.append((row, column))
    return dirty_cells

def move_to_target(robot_position, target):
    row, column = robot_position
    target_row, target_column = target
    if row < target_row:
        return "вниз"
    if row > target_row:
        return "вверх"
    if column < target_column:
        return "вправо"
    return "влево"

def get_agent_state(robot_position, battery):
    row, column = robot_position
    if not find_dirty_cells():
        return "завершение"
    if battery <= reserve_charge:
        if robot_position == charger_position:
            return "зарядка"
        return "возвращение на зарядку"
    if room[row][column] == "$":
        return "уборка"
    return "движение"

def choose_action(robot_position, battery):
    row, column = robot_position
    if battery <= reserve_charge:
        if robot_position == charger_position:
            return "зарядиться"
        return move_to_target(robot_position, charger_position)
    if room[row][column] == "$":
        return "убрать"
    dirty_cells = find_dirty_cells()
    target = min(dirty_cells, key=lambda cell: abs(cell[0] - row) + abs(cell[1] - column))
    return move_to_target(robot_position, target)

def update_environment(robot_position, battery, action):
    row, column = robot_position
    if action == "убрать":
        room[row][column] = "."
        battery -= cleaning_cost
    elif action == "зарядиться":
        battery = max_battery
    elif action == "вверх":
        row -= 1
    elif action == "вниз":
        row += 1
    elif action == "влево":
        column -= 1
    elif action == "вправо":
        column += 1
    return (row, column), battery

robot_position = charger_position
battery = 20
step = 0

print("Обозначения:")
print("R - робот, C - зарядная станция, $ - грязная клетка, . - чистая клетка")
print(f"Начальный заряд: {battery}%")
print("\nНачальное состояние комнаты:")
print_room(robot_position)

while get_agent_state(robot_position, battery) != "завершение":
    agent_state = get_agent_state(robot_position, battery)
    action = choose_action(robot_position, battery)
    robot_position, battery = update_environment(robot_position, battery, action,)
    step += 1
    print(f"\nШаг {step}")
    print(f"Состояние агента: {agent_state}")
    print(f"Действие: {action}")
    print(f"Заряд: {battery}%")
    print_room(robot_position)
print("\nВсе клетки очищены.")
