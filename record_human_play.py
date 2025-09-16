# record_human_play.py
import time
import keyboard
import pyautogui
import numpy as np
import cv2
import os
import pickle
import config as config  # Импортируем наш конфиг для размеров картинки

SAVE_PATH = "human_expert_data.pkl"
FRAME_RATE = 15  # Записываем 15 кадров в секунду, чтобы не создавать огромные файлы

def capture_and_process_frame():
    """Захватывает и обрабатывает кадр, как это делает среда."""
    screenshot = pyautogui.screenshot(region=config.MONITOR_REGION)
    img_np = np.array(screenshot)
    gray_img = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray_img, (config.IMG_WIDTH, config.IMG_HEIGHT), interpolation=cv2.INTER_AREA)
    return resized

def main():
    print("--- Сбор экспертных данных ---")
    print("Переключитесь на окно с игрой.")
    print("Нажмите 'R', чтобы начать/остановить запись.")
    print("Нажимайте 'Стрелку вверх' для прыжка.")
    print("Нажмите 'Q', чтобы выйти.")

    is_recording = False
    recorded_data = []

    while True:
        if keyboard.is_pressed('q'):
            break
        
        if keyboard.is_pressed('r'):
            is_recording = not is_recording
            if is_recording:
                print("\n>>> Запись НАЧАТА! <<<")
            else:
                print("\n||| Запись ОСТАНОВЛЕНА. |||")
            time.sleep(0.5) # Защита от двойного нажатия

        if is_recording:
            start_time = time.time()
            
            # Захватываем состояние (кадр)
            state = capture_and_process_frame()
            
            # Определяем действие (нажата ли кнопка прыжка)
            action = 1 if keyboard.is_pressed('up arrow') else 0
            
            # Просто добавляем состояние и действие
            # Награды и прочее мы рассчитаем позже
            recorded_data.append((state, action))
            
            print(f"Записано кадров: {len(recorded_data)}", end='\r')

            # Поддерживаем заданную частоту кадров
            elapsed_time = time.time() - start_time
            sleep_time = (1.0 / FRAME_RATE) - elapsed_time
            if sleep_time > 0:
                time.sleep(sleep_time)

    if recorded_data:
        print(f"\nСохранение {len(recorded_data)} кадров в файл {SAVE_PATH}...")
        with open(SAVE_PATH, 'wb') as f:
            pickle.dump(recorded_data, f)
        print("Сохранение завершено.")

if __name__ == "__main__":
    main()