"""Action-value agents that share a text interface and a joint action space."""

from collections import deque
import random

import numpy as np
import torch
from torch import nn


GAMMA = 0.95


class TabularQ:
    def __init__(self, action_count):
        self.action_count = action_count
        self.table = {}

    def values(self, observation):
        row = self.table.get(observation)
        return np.zeros(self.action_count) if row is None else row

    def learn(self, observation, action, reward, following, done):
        row = self.table.setdefault(observation, np.zeros(self.action_count))
        target = reward if done else reward + GAMMA * self.values(following).max()
        row[action] += 0.2 * (target - row[action])


class LinearQ:
    def __init__(self, encoder, action_count):
        self.encode = encoder
        self.weights = np.zeros((action_count, len(encoder)))

    def values(self, observation):
        return self.weights @ self.encode(observation)

    def learn(self, observation, action, reward, following, done):
        features = self.encode(observation)
        value = self.weights[action] @ features
        target = reward if done else reward + GAMMA * self.values(following).max()
        self.weights[action] += 0.15 * (target - value) * features


class DeepQ:
    def __init__(self, encoder, action_count, seed):
        self.encode = encoder
        self.rng = random.Random(seed)
        torch.manual_seed(seed)
        self.online = nn.Sequential(nn.Linear(len(encoder), 32), nn.ReLU(), nn.Linear(32, action_count))
        self.target = nn.Sequential(nn.Linear(len(encoder), 32), nn.ReLU(), nn.Linear(32, action_count))
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=0.003)
        self.replay = deque(maxlen=3000)
        self.updates = 0

    @torch.no_grad()
    def values(self, observation):
        return self.online(torch.from_numpy(self.encode(observation))).numpy()

    def learn(self, observation, action, reward, following, done):
        self.replay.append((self.encode(observation), action, reward, self.encode(following), done))
        if len(self.replay) < 32:
            return
        states, actions, rewards, following, finished = zip(*self.rng.sample(self.replay, 32))
        actions = torch.tensor(actions).reshape(-1, 1)
        rewards = torch.tensor(rewards, dtype=torch.float32)
        finished = torch.tensor(finished, dtype=torch.bool)
        values = self.online(torch.from_numpy(np.stack(states))).gather(1, actions).squeeze(1)
        with torch.no_grad():
            next_values = self.target(torch.from_numpy(np.stack(following))).amax(dim=1)
            targets = rewards + GAMMA * next_values.masked_fill(finished, 0)
        loss = nn.functional.smooth_l1_loss(values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        if self.updates % 60 == 0:
            self.target.load_state_dict(self.online.state_dict())
