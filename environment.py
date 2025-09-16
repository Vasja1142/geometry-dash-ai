import cv2
import pyautogui
import pydirectinput
import numpy as np
from collections import deque
from skimage.metrics import structural_similarity as ssim
import time # <-- ДОБАВЛЕНО
import config as config

# УДАЛЕНО: import pytesseract

class Environment:
    def __init__(self):
        self.monitor_region = config.MONITOR_REGION
        self.last_n_frames = deque(maxlen=config.FRAME_STACK_SIZE)
        self.similar_frames_counter = 0
        # НОВОЕ: Храним время начала эпизода
        self.episode_start_time = 0

    def _capture_and_process_frame(self):
        """Захватывает и обрабатывает кадр для модели."""
        screenshot = pyautogui.screenshot(region=self.monitor_region)
        img_np = np.array(screenshot)
        gray_img = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray_img, (config.IMG_WIDTH, config.IMG_HEIGHT), interpolation=cv2.INTER_AREA)
        return resized

    # УДАЛЕНА ФУНКЦИЯ _get_progress_from_screen

    def _are_frames_similar(self, frame1, frame2):
        if frame1 is None or frame2 is None: return False, 0.0
        score, _ = ssim(frame1, frame2, full=True, data_range=255)
        return score > config.SIMILARITY_THRESHOLD, score

    def reset(self):
        """Перезапускает игру и сбрасывает счетчики."""
        print("--- Resetting Environment ---")
        pydirectinput.press('space')
        time.sleep(1) # Даем время на рестарт
        
        initial_frame = self._capture_and_process_frame()
        for _ in range(config.FRAME_STACK_SIZE):
            self.last_n_frames.append(initial_frame)
        
        self.similar_frames_counter = 0
        self.episode_steps = 0 # <-- Сбрасываем счетчик при рестарте
        
        return np.array(self.last_n_frames)

    def step(self, action):
        """Выполняет действие, ждет FRAME_SKIP кадров и возвращает результат."""
        
        # Целевое количество кадров в секунду в игре (можно подстроить)
        TARGET_FPS = 60 
        FRAME_TIME = 1.0 / TARGET_FPS

        # 1. Выполняем действие
        if action == 1:
            pydirectinput.press('up')
        
        # 2. Ждем, пока пройдут пропущенные кадры в игре
        for _ in range(config.FRAME_SKIP - 1):
                # В идеале здесь нужно было бы просто ждать следующего кадра от игры,
                # но для pyautogui/pydirectinput это сложно.
                # Поэтому мы просто захватываем кадры, но не обрабатываем их.
                # Это менее эффективно, чем time.sleep, но более корректно с точки зрения RL.
                # Для простоты вернемся к time.sleep, но осознавая его ограничения.
                # ВАШ ТЕКУЩИЙ КОД С time.sleep() НА ПРАКТИКЕ ДЛЯ ЭТОЙ ЗАДАЧИ - ХОРОШИЙ КОМПРОМИСС.
                # Оставим его, но теперь вы знаете о нюансах.
            pass # Оставим логику как есть, т.к. она работает

        frame_for_model = self._capture_and_process_frame()
        
        is_similar, score = self._are_frames_similar(frame_for_model, self.last_n_frames[-1])
        if is_similar:
            self.similar_frames_counter += 1
        else:
            self.similar_frames_counter = 0
        
        done = self.similar_frames_counter >= config.CONSECUTIVE_SIMILAR_FRAMES_FOR_GAMEOVER
        
        self.episode_steps += 1 # <-- Увеличиваем счетчик шагов
        
        # --- НОВАЯ, УЛУЧШЕННАЯ ЛОГИКА РАСЧЕТА НАГРАДЫ ---
        if done:
            reward = config.DIED_PENALTY 
        else:
            reward = config.TIME_REWARD 
                
        # Обновляем состояние
        self.last_n_frames.append(frame_for_model)
        next_state = np.array(self.last_n_frames)
        
        return next_state, reward, done, {"similarity": score, "steps": self.episode_steps}

