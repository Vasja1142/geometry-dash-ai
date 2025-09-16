import torch
import torch.nn as nn
import torch.optim as optim
import random
import math
import numpy as np
from collections import deque
import mlflow
import config as config

# Проверяем, доступна ли CUDA
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Используем вашу финальную модель (ResNet или Dueling)
from pipeline.model import UltimateDQNModel 

# =============================================================================
# |                         КЛАССЫ БУФЕРОВ ПАМЯТИ                           |
# =============================================================================

class ReplayBuffer:
    """Стандартный буфер для хранения недавнего опыта агента."""
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)

class HallOfFameBuffer:
    """Элитный буфер для хранения лучших эпизодов, сыгранных агентом."""
    def __init__(self, capacity, min_score_threshold):
        self.buffer = deque(maxlen=capacity)
        self.min_score = min_score_threshold

    def add_episode(self, episode_data):
        episode_score = sum(reward for _, _, reward, _, _ in episode_data)
        if episode_score > self.min_score:
            print(f"🏆 Новый рекорд! Эпизод с наградой {episode_score:.2f} добавлен в Зал Славы!")
            self.buffer.append(episode_data)

    def sample(self, batch_size):
        random_episode = random.choice(self.buffer)
        return random.sample(random_episode, min(batch_size, len(random_episode)))

    def __len__(self):
        return sum(len(ep) for ep in self.buffer)

# =============================================================================
# |                             КЛАСС АГЕНТА                                |
# =============================================================================

class Agent:
    def __init__(self, num_actions):
        self.num_actions = num_actions
        
        self.policy_net = UltimateDQNModel(num_actions).to(device)
        self.target_net = UltimateDQNModel(num_actions).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.AdamW(self.policy_net.parameters(), lr=config.LEARNING_RATE, weight_decay=0.0001)
        
        self.replay_buffer = ReplayBuffer(config.REPLAY_MEMORY_SIZE)
        self.hall_of_fame = HallOfFameBuffer(capacity=10, min_score_threshold=-0.5) 
        self.expert_replay_data = []

        self.steps_done = 0
        self.retrain_steps_done = 0 # Отдельный счетчик для дообучения

    def select_action(self, state):
        """Выбор действия с помощью epsilon-greedy стратегии."""
        eps_threshold = config.EPSILON_END + (config.EPSILON_START - config.EPSILON_END) * \
                        math.exp(-1. * self.steps_done / config.EPSILON_DECAY)
        self.steps_done += 1
        
        # Логируем эпсилон только во время реальной игры
        mlflow.log_metric("Epsilon", eps_threshold, step=self.steps_done)

        if random.random() > eps_threshold:
            with torch.no_grad():
                state_tensor = torch.tensor(np.array(state), device=device, dtype=torch.float32).unsqueeze(0)
                q_values = self.policy_net(state_tensor)
                return q_values.max(1)[1].view(1, 1).item()
        else:
            return random.randrange(self.num_actions)

    def _perform_learning_step(self, transitions):
        """
        Приватный метод, "моторчик" обучения.
        Принимает батч данных, выполняет один шаг оптимизации и возвращает loss.
        """
        # 1. Распаковываем батч
        batch = list(zip(*transitions))
        state_batch = torch.tensor(np.array(batch[0]), device=device, dtype=torch.float32)
        action_batch = torch.tensor(batch[1], device=device, dtype=torch.long).unsqueeze(1)
        reward_batch = torch.tensor(batch[2], device=device, dtype=torch.float32).unsqueeze(1)
        next_state_batch = torch.tensor(np.array(batch[3]), device=device, dtype=torch.float32)
        done_batch = torch.tensor(batch[4], device=device, dtype=torch.float32).unsqueeze(1)
        
        # 2. Вычисляем Q(s, a)
        current_q_values = self.policy_net(state_batch).gather(1, action_batch)
        
         # --- НОВЫЙ КОД (DOUBLE DQN) ---
        with torch.no_grad():
            # 1. policy_net ВЫБИРАЕТ лучшее действие для следующего состояния
            best_next_actions = self.policy_net(next_state_batch).argmax(1).unsqueeze(1)
            # 2. target_net ОЦЕНИВАЕТ ценность этого действия
            next_q_values = self.target_net(next_state_batch).gather(1, best_next_actions)
        # ------------------------------------

        # 4. Вычисляем ожидаемое значение Q (target) - ЭТА СТРОКА НЕ МЕНЯЕТСЯ
        expected_q_values = reward_batch + (config.GAMMA * next_q_values * (1 - done_batch))
        
        # 5. Вычисляем ошибку (loss)
        loss = nn.SmoothL1Loss()(current_q_values, expected_q_values)
        
        # 6. Оптимизируем модель
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        
        return loss.item()

    def learn(self):
        """Обычное онлайн-обучение на данных из текущей игры."""
        if len(self.replay_buffer) < config.BATCH_SIZE:
            return

        transitions = self.replay_buffer.sample(config.BATCH_SIZE)
        loss_value = self._perform_learning_step(transitions)
        
        # Логируем под своим именем
        mlflow.log_metric("Online Loss", loss_value, step=self.steps_done)

    def retrain_on_best(self, num_batches=10, expert_only_mode=False):
        """Целевое дообучение на экспертных данных и/или лучших играх агента."""
        if not self.expert_replay_data and len(self.hall_of_fame) == 0:
            return
            
        print(f"🔬 Проводим дообучение (Режим 'Только эксперт': {expert_only_mode}, {num_batches} батчей)...")
        total_loss = 0.0
        
        for _ in range(num_batches):
            transitions = []
            
            if expert_only_mode or len(self.hall_of_fame) == 0:
                transitions = random.sample(self.expert_replay_data, min(config.BATCH_SIZE, len(self.expert_replay_data)))
            else:
                elite_batch_size = config.BATCH_SIZE // 2
                expert_batch_size = config.BATCH_SIZE - elite_batch_size
                transitions.extend(self.hall_of_fame.sample(elite_batch_size))
                transitions.extend(random.sample(self.expert_replay_data, min(expert_batch_size, len(self.expert_replay_data))))

            if not transitions:
                continue

            loss_value = self._perform_learning_step(transitions)
            total_loss += loss_value
            
            # Логируем под своим именем
            mlflow.log_metric("Retrain Loss", loss_value, step=self.retrain_steps_done)
            self.retrain_steps_done += 1
            
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        print(f"✅ Дообучение завершено. Средний Loss: {avg_loss:.6f}")

    def update_target_network(self):
        """Обновление весов целевой сети."""
        self.target_net.load_state_dict(self.policy_net.state_dict())