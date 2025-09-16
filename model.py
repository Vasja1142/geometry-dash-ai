# model.py
import torch
import torch.nn as nn
import config as config
import numpy as np

# =============================================================================
# |                         СТРОИТЕЛЬНЫЕ БЛОКИ МОДЕЛИ                         |
# =============================================================================

class SEBlock(nn.Module):
    """Squeeze-and-Excitation Block: Учится фокусироваться на важных признаках."""
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.GELU(),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class ResidualBlock(nn.Module):
    """
    Остаточный блок с Batch Normalization и SE-модулем.
    Это сердце нашей ResNet.
    """
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        # Первый сверточный слой блока
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels) # <-- BatchNorm!
        
        # Второй сверточный слой блока
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels) # <-- BatchNorm!
        
        # Модуль внимания
        self.se = SEBlock(out_channels)
        
        # Соединение для обхода (shortcut), если меняется размерность
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels) # <-- BatchNorm!
            )

    def forward(self, x):
        out = nn.GELU()(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)  # Применяем внимание
        out += self.shortcut(x) # Добавляем исходный сигнал
        out = nn.GELU()(out)
        return out

# =============================================================================
# |                     ФИНАЛЬНАЯ АРХИТЕКТУРА МОДЕЛИ                        |
# =============================================================================

class UltimateDQNModel(nn.Module):
    def __init__(self, num_actions=2):
        super(UltimateDQNModel, self).__init__()
        in_channels = config.FRAME_STACK_SIZE

        # 1. Начальный сверточный слой для грубой обработки
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.gelu = nn.GELU()
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 2. Стэки из остаточных блоков для глубокого извлечения признаков
        self.layer2 = self._make_layer(64, 128, num_blocks=2, stride=2)
        self.layer3 = self._make_layer(128, 256, num_blocks=2, stride=2)
        
        # Вспомогательный слой для определения размера выхода
        self.feature_extractor_head = nn.Sequential(self.conv1, self.bn1, self.gelu, self.maxpool, 
                                                     self.layer2, self.layer3)
        
        conv_output_size = self._get_conv_output_size()

        # 3. Dueling Head для разделения V(s) и A(s,a)
        self.value_stream = nn.Sequential(
            nn.Linear(conv_output_size, 512),
            nn.GELU(),
            nn.Linear(512, 1)
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(conv_output_size, 512),
            nn.GELU(),
            nn.Linear(512, num_actions)
        )

    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        """Вспомогательная функция для создания слоя из нескольких ResBlock."""
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(ResidualBlock(in_channels, out_channels, stride=s))
            in_channels = out_channels
        return nn.Sequential(*layers)

    def _get_conv_output_size(self):
        """Расчет размера выхода сверточной части."""
        dummy_input = torch.zeros(1, config.FRAME_STACK_SIZE, config.IMG_HEIGHT, config.IMG_WIDTH)
        output = self.feature_extractor_head(dummy_input)
        return int(np.prod(output.size()))

    def forward(self, x):
        # Нормализация входных данных
        x = x / 255.0
        
        # Прогон через сверточную часть
        features = self.maxpool(self.gelu(self.bn1(self.conv1(x))))
        features = self.layer2(features)
        features = self.layer3(features)
        
        # Выравнивание для полносвязных слоев
        features = features.view(x.size(0), -1)

        # Прогон через Dueling Head
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        
        # Комбинирование для получения Q-значений
        q_values = values + (advantages - advantages.mean(dim=1, keepdim=True))
        
        return q_values