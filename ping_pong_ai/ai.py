import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque


class BallCNN(nn.Module):
    """
    Свёрточная сеть для предсказания позиции мяча и центра диска по изображению.
    Параметры:
        fc_sizes: список размеров полносвязных слоёв после свёрток
        tuple_height: высота входного изображения (после масштабирования)
        tuple_width: ширина входного изображения
    """
    def __init__(self, fc_sizes, tuple_height, tuple_width):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU()
        )
        dummy = torch.zeros(1, 3, tuple_height, tuple_width)
        out = self.conv(dummy)
        self.flat_size = out.view(1, -1).size(1)

        layers = []
        prev = self.flat_size
        for size in fc_sizes:
            layers.append(nn.Linear(prev, size))
            layers.append(nn.ReLU())
            prev = size
        layers.append(nn.Linear(prev, 4))
        self.fc = nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return torch.sigmoid(x)


class ControllerNet(nn.Module):
    """
    Полносвязная сеть для контроллера (управление моторами).
    Параметры:
        fc_sizes: список размеров скрытых слоёв
        input_dim: размер входного вектора (обычно STACK_SIZE * STATE_DIM)
    """
    def __init__(self, fc_sizes, input_dim):
        super().__init__()
        layers = []
        prev = input_dim
        for size in fc_sizes:
            layers.append(nn.Linear(prev, size))
            layers.append(nn.ReLU())
            prev = size
        layers.append(nn.Linear(prev, 27))
        self.fc = nn.Sequential(*layers)

    def forward(self, x):
        return self.fc(x)


class DQNAgent:
    """
    Агент глубокого Q-обучения для контроллера.
    Параметры:
        model: обучемая сеть (ControllerNet)
        controller_fc_sizes: архитектура скрытых слоёв (для создания target-сети)
        input_dim: размер входа
        lr, gamma, eps_start, eps_decay, eps_min, update_every, memory_size
    """
    def __init__(self, model, controller_fc_sizes, input_dim,
                 lr=0.002, gamma=0.99, eps_start=1.0, eps_decay=0.9995,
                 eps_min=0.05, update_every=100, memory_size=5000):
        self.model = model
        self.target_model = ControllerNet(controller_fc_sizes, input_dim)
        self.target_model.load_state_dict(model.state_dict())
        self.target_model.eval()

        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.memory = deque(maxlen=memory_size)

        self.gamma = gamma
        self.epsilon = eps_start
        self.eps_decay = eps_decay
        self.eps_min = eps_min
        self.update_every = update_every
        self.steps = 0
        self.latest_loss = 0.0

    def act(self, stacked_state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(27)
        state_t = torch.FloatTensor(stacked_state).unsqueeze(0)
        with torch.no_grad():
            return torch.argmax(self.model(state_t)).item()

    def remember(self, s, a, r, ns, d):
        self.memory.append((s, a, r, ns, d))

    def replay(self, batch_size=64):
        if len(self.memory) < batch_size:
            return
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions).unsqueeze(1)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones)

        cur_q = self.model(states).gather(1, actions).squeeze()
        with torch.no_grad():
            nxt_q = self.target_model(next_states).max(1)[0]
            target_q = rewards + self.gamma * nxt_q * (1 - dones)

        loss = self.criterion(cur_q, target_q)
        self.latest_loss = loss.item()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.steps += 1
        if self.steps % self.update_every == 0:
            self.target_model.load_state_dict(self.model.state_dict())