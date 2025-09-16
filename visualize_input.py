# visualize_input.py
import cv2
import numpy as np
import pickle
import time
import keyboard # Убедитесь, что библиотека установлена: pip install keyboard

# Импортируем наши собственные модули
import config as config
from environment import Environment

def create_visualization_grid(state, original_shape):
    """
    Создает красивую сетку 2x2 для визуализации стека из 4-х кадров.
    """
    if state is None:
        return np.zeros((250, 550, 3), dtype=np.uint8)

    # Размеры каждого кадра
    h, w = state.shape[1], state.shape[2]
    
    # Создаем большое черное полотно
    padding = 20
    grid_h = 2 * h + 3 * padding
    grid_w = 2 * w + 3 * padding
    grid = np.zeros((grid_h, grid_w), dtype=np.uint8)

    # Распаковываем 4 кадра из состояния
    frames = [state[i] for i in range(config.FRAME_STACK_SIZE)]
    
    # Названия для каждого окна
    labels = [
        "Diff (t-3 vs t-4)", 
        "Diff (t-2 vs t-3)", 
        "Diff (t-1 vs t-2)", 
        "Base Frame (t)"
    ]

    # Размещаем кадры на сетке
    positions = [(padding, padding), (padding, w + 2*padding), 
                 (h + 2*padding, padding), (h + 2*padding, w + 2*padding)]

    for i, frame in enumerate(frames):
        y, x = positions[i]
        grid[y:y+h, x:x+w] = frame
        # Добавляем текст
        cv2.putText(grid, labels[i], (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)

    # Добавляем общую информацию
    cv2.putText(grid, f"Input Shape: {state.shape}", (padding, grid_h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
    cv2.putText(grid, f"Original Res: {original_shape}", (grid_w - 200, grid_h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
    
    return grid


def visualize_expert_data():
    """Режим 1: Просмотр обработанных данных из файла."""
    print("--- Загрузка экспертных данных ---")
    try:
        with open("human_expert_data.pkl", 'rb') as f:
            expert_data = pickle.load(f)
    except FileNotFoundError:
        print("❌ Файл human_expert_data.pkl не найден! Сначала запишите данные.")
        return

    print(f"Загружено {len(expert_data)} сырых кадров.")
    
    processed_states = []
    # Используем тот же код обработки, что и в train.py
    for i in range(config.FRAME_STACK_SIZE, len(expert_data) - 1):
        base_frame_s = expert_data[i][0]
        diffs_s = [cv2.subtract(expert_data[j][0], expert_data[j-1][0]) for j in range(i, i - config.FRAME_STACK_SIZE + 1, -1)]
        diffs_s.reverse()
        current_s = np.array(diffs_s + [base_frame_s])
        processed_states.append(current_s)

    print(f"Сгенерировано {len(processed_states)} состояний для просмотра.")
    print("\n--- Управление ---")
    print("Правая стрелка -> Следующий кадр")
    print("Левая стрелка  <- Предыдущий кадр")
    print("Q - Выход")
    
     
    # --- НОВЫЙ КОД: Создаем окно с возможностью изменения размера ---
    window_name = "Expert Data Viewer"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    # -----------------------------------------------------------
    
    index = 0
    while True:
        state = processed_states[index]
        vis_grid = create_visualization_grid(state, config.MONITOR_REGION[2:])
        
        # --- НОВЫЙ КОД: Изменяем размер окна для удобства ---
        # Вы можете поиграть с этими значениями
        desired_width = vis_grid.shape[1] * 2 
        desired_height = vis_grid.shape[0] * 2
        cv2.resizeWindow(window_name, desired_width, desired_height)
        # ----------------------------------------------------
        
        # Обновляем заголовок окна
        cv2.setWindowTitle(window_name, f"Expert Data Viewer (Frame {index + 1}/{len(processed_states)})")
        
        cv2.imshow(window_name, vis_grid) # Используем имя окна
        
        key = cv2.waitKey(0) & 0xFF


def visualize_live_data():
    """Режим 2: Просмотр данных из игры в реальном времени."""
    print("\n--- Запуск среды в реальном времени ---")
    print("Переключитесь на окно с игрой через 5 секунд...")
    time.sleep(5)
    
    env = Environment()
    state = env.reset()
    
    print("--- Управление ---")
    print("Q - Выход")

    # --- НОВЫЙ КОД: Создаем окно с возможностью изменения размера ---
    window_name = "Live Environment Viewer"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    # -----------------------------------------------------------
    
    while True:
        next_state, _, done, _ = env.step(action=0)
        
        vis_grid = create_visualization_grid(state, config.MONITOR_REGION[2:])
        
        # --- НОВЫЙ КОД: Изменяем размер окна для удобства ---
        # Устанавливаем те же размеры, что и в другой функции
        desired_width = vis_grid.shape[1] * 2
        desired_height = vis_grid.shape[0] * 2
        cv2.resizeWindow(window_name, desired_width, desired_height)
        # ----------------------------------------------------
        
        cv2.imshow(window_name, vis_grid) # Используем имя окна
        
        if done:
            print("Эпизод завершен, перезапуск...")
            state = env.reset()
        else:
            state = next_state
            
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cv2.destroyAllWindows()


if __name__ == "__main__":
    print("Выберите режим визуализации:")
    print("1: Просмотреть записанные экспертные данные (из .pkl файла)")
    print("2: Посмотреть данные из игры в реальном времени")
    
    choice = input("Введите 1 или 2: ")
    
    if choice == '1':
        visualize_expert_data()
    elif choice == '2':
        visualize_live_data()
    else:
        print("Неверный выбор.")