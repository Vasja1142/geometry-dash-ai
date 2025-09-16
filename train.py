import time
import mlflow
import config as config
import torch # Убедитесь, что torch импортирован
import random
import math
import pickle
from agent import Agent
from environment import Environment
from collections import deque
import numpy as np

def main():
    """
    Основная логика обучения. Эта функция УЖЕ запущена внутри mlflow.start_run().
    """
    # 1. Инициализация всего, КРОМЕ MLflow run
    env = Environment()
    agent = Agent(num_actions=2)

    scheduler = torch.optim.lr_scheduler.ExponentialLR(agent.optimizer, gamma=0.99999)
    expert_data_loaded = False
    try:
        with open("human_expert_data.pkl", 'rb') as f:
            expert_data = pickle.load(f)
        print(f"Загружено {len(expert_data)} экспертных кадров.")

        # Проверяем, достаточно ли данных для создания хотя бы одного перехода
        if len(expert_data) < config.FRAME_STACK_SIZE + 1:
            print(f"❌ ОШИБКА: Файл с экспертными данными слишком мал ({len(expert_data)} кадров).")
            print("Пожалуйста, перезапишите данные, сыграв хотя бы несколько секунд.")
            return

        # Напрямую создаем переходы (s, a, r, s', d)
        # Итерируем по всем кадрам, для которых можно собрать полный state и next_state
        for i in range(config.FRAME_STACK_SIZE - 1, len(expert_data) - 1):
            # Собираем текущее состояние (state): 4 кадра до текущего момента i
            state_frames = [expert_data[j][0] for j in range(i - config.FRAME_STACK_SIZE + 1, i + 1)]
            current_s = np.array(state_frames)
            
            # Действие было совершено в момент i
            action = expert_data[i][1]
            
            # Собираем следующее состояние (next_state): сдвигаем окно на 1 кадр в будущее
            next_state_frames = [expert_data[j][0] for j in range(i - config.FRAME_STACK_SIZE + 2, i + 2)]
            next_s = np.array(next_state_frames)
            
            # Для экспертных данных награда всегда за выживание, и эпизод не окончен
            reward = config.TIME_REWARD
            done = False

            agent.expert_replay_data.append((current_s, action, reward, next_s, done))
        
        print(f"Агент получил {len(agent.expert_replay_data)} экспертных переходов.")
        
        if len(agent.expert_replay_data) > 0:
            expert_data_loaded = True
        else:
            # Эта ошибка теперь сработать не должна, но оставим ее как предохранитель
            print("❌ ОШИБКА: Не удалось создать ни одного экспертного перехода из данных.")
            return

    except FileNotFoundError:
        print("⚠️ Файл с экспертными данными не найден. Начинаем с нуля.")

    # 2. Логируем параметры (run уже активен, так что можно логировать)
    config_dict = {key: value for key, value in config.__dict__.items() if not key.startswith('__')}
    mlflow.log_params(config_dict)
    
    try:
        # ...
        print(f"Агент получил {len(agent.expert_replay_data)} экспертных переходов.")
    except FileNotFoundError:
        print("Файл с экспертными данными не найден. Начинаем с нуля.")
        # Если данных нет, нет смысла продолжать эту стратегию
        return

    # ======================================================================
    # |      ФАЗА 1: ЧИСТОЕ ПОДРАЖАНИЕ (IMITATION LEARNING)               |
    # ======================================================================
    print("\n--- 🎓 ФАЗА 1: Начинаем пред-обучение на данных эксперта ---")
    # Заставляем агента многократно учиться ТОЛЬКО на вашей игре
    agent.retrain_on_best(
        num_batches=config.IMITATION_LEARNING_BATCHES, 
        expert_only_mode=True
    )
    print("--- ✅ Пред-обучение завершено. Агент получил базовые навыки. ---\n")
    
    # Сбросим счетчик шагов, чтобы эпсилон начал спадать с начала игры
    agent.steps_done = 0 
    
    # ======================================================================
    # |      ФАЗА 2: ПРАКТИКА ПОД ПРИСМОТРОМ                              |
    # ======================================================================
    print("--- 🚀 ФАЗА 2: Начинаем основной цикл (игра + дообучение) ---\n")
    try:
        for episode in range(1, 100000):
            state = env.reset()
            # ... (остальная часть цикла, как была: current_episode_data, while True, и т.д.)
            # ...
            # ------------------------------------------------------------------
            episode_reward = 0
            current_episode_data = []

            while True:
                action = agent.select_action(state)
                next_state, reward, done, info = env.step(action)
                
                agent.replay_buffer.push(state, action, reward, next_state, done)
                current_episode_data.append((state, action, reward, next_state, done))
                
                # Обычное обучение на недавнем опыте
                if len(agent.replay_buffer) > config.LEARNING_START_SIZE:
                    agent.learn()
                
                state = next_state
                episode_reward += reward
                
                if agent.steps_done % config.TARGET_UPDATE_FREQUENCY == 0 and agent.steps_done > 0:
                    agent.update_target_network()
                
                if done:
                    agent.hall_of_fame.add_episode(current_episode_data)
                    
                    # Проверяем, достиг ли лучший результат агента нужного порога
                    use_hof = agent.hall_of_fame.min_score >= config.HOF_USAGE_THRESHOLD
                    
                    if len(agent.replay_buffer) > config.LEARNING_START_SIZE:
                        if not use_hof:
                            agent.retrain_on_best(num_batches=config.RETRAIN_BATCHES, expert_only_mode=True)
                        else:
                            print("🎉 Агент достиг порога! Используем Зал Славы для дообучения.")
                            agent.retrain_on_best(num_batches=config.RETRAIN_BATCHES, expert_only_mode=False)
                    
                    break

        

            # ===============================================================
            # |                БЛОК ЛОГИРОВАНИЯ И СОХРАНЕНИЯ                |
            # ===============================================================
            
            # 1. Рассчитываем метрики эпизода
            episode_steps = len(current_episode_data)
            
            # Рассчитываем текущий эпсилон для отображения
            current_epsilon = config.EPSILON_END + (config.EPSILON_START - config.EPSILON_END) * \
                              math.exp(-1. * agent.steps_done / config.EPSILON_DECAY)

            # 2. Выводим информацию в консоль
            #    - Reward: Общая награда за эпизод. Ищем положительную динамику.
            #    - Steps: Сколько шагов прожил агент. САМАЯ ВАЖНАЯ МЕТРИКА!
            #    - Epsilon: Насколько агент "случайный". Показывает стадию обучения.
            #    - HoF Size: Сколько рекордов в "Зале Славы".
            print(
                f"Ep: {episode: <5} | "
                f"Reward: {episode_reward: <8.2f} | "
                f"Steps: {episode_steps: <4} | "
                f"Epsilon: {current_epsilon:.4f} | "
                f"HoF Size: {len(agent.hall_of_fame.buffer)}"
            )

            # 3. Логируем метрики в MLflow для построения графиков
            mlflow.log_metric("Episode Reward", episode_reward, step=episode)
            mlflow.log_metric("Episode Steps", episode_steps, step=episode)
            # Логируем эпсилон относительно общего числа шагов, а не эпизодов
            mlflow.log_metric("Epsilon", current_epsilon, step=agent.steps_done)

            # 4. Периодически сохраняем модель
            #    Это критически важно для долгих сессий обучения.
            if episode % 50 == 0:
                print(f"\n--- 💾 Сохранение модели на эпизоде {episode} ---\n")
                mlflow.pytorch.log_model(agent.policy_net, f"model_episode_{episode}")
            
            scheduler.step()
            # Можно добавить логирование LR, чтобы видеть его изменение
            if episode % 50 == 0:
                current_lr = agent.optimizer.param_groups[0]['lr']
                mlflow.log_metric("Learning Rate", current_lr, step=episode)
                print(f"--- Текущая скорость обучения: {current_lr:.8f} ---")
            # ----------------------------------------------------
            # ===============================================================

    except KeyboardInterrupt:
        print("\nОбучение прервано пользователем. Сохранение финальной модели...")
        mlflow.pytorch.log_model(agent.policy_net, "final_model_interrupted")
    finally:
        print("Завершение работы. Сохранение последней версии модели.")
        mlflow.pytorch.log_model(agent.policy_net, "final_model")
        print("Готово.")



class MockEnvironment:
    """Простая среда, где действие '1' всегда хорошо, а '0' - всегда плохо."""
    def __init__(self):
        # Нам нужен только dummy_state правильной формы
        self.dummy_state = np.zeros((config.FRAME_STACK_SIZE, config.IMG_HEIGHT, config.IMG_WIDTH))

    def reset(self):
        print("--- Mock Environment Reset ---")
        return self.dummy_state

    def step(self, action):
        if action == 1: # Правильное действие
            reward = 1.0
        else: # Неправильное действие
            reward = -1.0
        
        done = True # Эпизод всегда заканчивается сразу
        
        return self.dummy_state, reward, done, {}
    
if __name__ == "__main__":
    # 1. Устанавливаем имя эксперимента
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)
    
    # 2. ЗАПУСКАЕМ MLFLOW RUN. ЭТО ЕДИНСТВЕННЫЙ start_run В КОДЕ!
    with mlflow.start_run() as run:
        print(f"MLflow Run ID: {run.info.run_id}")
        
        # 3. Вызываем основную функцию, которая выполнит всю работу
        main()