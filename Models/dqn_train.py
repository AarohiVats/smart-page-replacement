import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque

# Hyperparameters
MEMORY_SIZE = 10000
BATCH_SIZE = 64
GAMMA = 0.95
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.98
LR = 0.0005
EPISODES = 100
FRAME_CAPACITY = 4

# Load data
df = pd.read_csv("C:/Users/aaroh/OneDrive/Desktop/Smart page replacement/Data/cleaned_combined1.csv")
max_page = df["page_number"].max()
max_freq = df["frequency"].max()
max_latency = df["latency"].max()

def get_state(row, memory_frame):
    state = [
        row["page_number"] / max_page,
        row["frequency"] / max_freq,
        row["latency"] / max_latency,
        row["hour"] / 23,
        row["minute"] / 59,
        row["second"] / 59,
    ]
    normalized_frame = [(p / max_page) for p in memory_frame]
    padded_frame = normalized_frame + [0.0] * (FRAME_CAPACITY - len(normalized_frame))
    return state + padded_frame

class QNetwork(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(QNetwork, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )

    def forward(self, x):
        return self.net(x)

class Agent:
    def __init__(self, state_size, action_size):
        self.memory = deque(maxlen=MEMORY_SIZE)
        self.model = QNetwork(state_size, action_size)
        self.target_model = QNetwork(state_size, action_size)
        self.target_model.load_state_dict(self.model.state_dict())
        self.optimizer = optim.Adam(self.model.parameters(), lr=LR)
        self.criterion = nn.MSELoss()
        self.epsilon = EPSILON_START
        self.action_size = action_size

    def act(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        with torch.no_grad():
            return torch.argmax(self.model(torch.tensor(state, dtype=torch.float32))).item()

    def remember(self, state, action, reward, next_state):
        self.memory.append((state, action, reward, next_state))

    def replay(self):
        if len(self.memory) < BATCH_SIZE:
            return
        batch = random.sample(self.memory, BATCH_SIZE)
        states, actions, rewards, next_states = zip(*batch)
        states = torch.tensor(states, dtype=torch.float32)
        next_states = torch.tensor(next_states, dtype=torch.float32)
        actions = torch.tensor(actions)
        rewards = torch.tensor(rewards, dtype=torch.float32)

        q_values = self.model(states).gather(1, actions.unsqueeze(1)).squeeze()
        next_q = self.target_model(next_states).max(1)[0].detach()
        target = rewards + GAMMA * next_q

        loss = self.criterion(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def update_epsilon(self):
        if self.epsilon > EPSILON_MIN:
            self.epsilon *= EPSILON_DECAY

    def update_target_model(self):
        self.target_model.load_state_dict(self.model.state_dict())

agent = Agent(state_size=6 + FRAME_CAPACITY, action_size=FRAME_CAPACITY)
for episode in range(EPISODES):
    memory_frame = []
    total_reward = 0
    hit_count = 0

    for i in range(len(df)):
        row = df.iloc[i]
        page = row["page_number"]
        state = get_state(row, memory_frame)

        hit = page in memory_frame
        if hit:
            action = memory_frame.index(page)
            reward = 3
            hit_count += 1
        else:
            reward = -1 * (1 + row["latency"] / max_latency)
            if len(memory_frame) < FRAME_CAPACITY:
                memory_frame.append(page)
                continue
            action = agent.act(state)
            memory_frame[action] = page

        next_state = get_state(df.iloc[i + 1], memory_frame) if i < len(df) - 1 else state
        agent.remember(state, action, reward, next_state)
        agent.replay()
        total_reward += reward

    agent.update_epsilon()
    agent.update_target_model()
    hit_rate = hit_count / len(df)
    print(f"Episode {episode + 1}: Reward = {total_reward:.2f}, Hit Rate = {hit_rate:.4f}, Epsilon = {agent.epsilon:.4f}")

torch.save(agent.model.state_dict(), "C:/Users/aaroh/OneDrive/Desktop/Smart page replacement/Models/final_dqn_model2.pth")