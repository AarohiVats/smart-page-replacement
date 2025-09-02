import pandas as pd
import torch
import torch.nn as nn
import numpy as np
from collections import deque

# Constants
FRAME_CAPACITY = 4
MODEL_PATH = "C:/Users/aaroh/OneDrive/Desktop/Smart page replacement/Models/final_dqn_model2.pth"
DATA_PATH = "C:/Users/aaroh/OneDrive/Desktop/Smart page replacement/Data/cleaned_combined1.csv"

# Load dataset
df = pd.read_csv(DATA_PATH)
print(f"Evaluating on: {DATA_PATH}")
print(f"Total Requests: {len(df)}")

max_page = df["page_number"].max()
max_freq = df["frequency"].max()
max_latency = df["latency"].max()

# -------------------------------------
# FIFO Algorithm
def fifo_algorithm(df):
    memory = deque(maxlen=FRAME_CAPACITY)
    hits = 0
    for _, row in df.iterrows():
        page = row["page_number"]
        if page in memory:
            hits += 1
        else:
            if len(memory) >= FRAME_CAPACITY:
                memory.popleft()
            memory.append(page)
    return hits / len(df)

# -------------------------------------
# LRU Algorithm
def lru_algorithm(df):
    memory = []
    hits = 0
    for _, row in df.iterrows():
        page = row["page_number"]
        if page in memory:
            hits += 1
            memory.remove(page)
        elif len(memory) >= FRAME_CAPACITY:
            memory.pop(0)
        memory.append(page)
    return hits / len(df)

# -------------------------------------
# DQN Model (MUST match `train_dqn.py`)
class DQN(nn.Module):
    def __init__(self, input_dim=10, output_dim=4):
        super(DQN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )

    def forward(self, x):
        return self.net(x)

# Feature prep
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

# -------------------------------------
# DQN Evaluation
def dqn_algorithm(df):
    model = DQN(input_dim=6 + FRAME_CAPACITY, output_dim=FRAME_CAPACITY)
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()

    memory_frame = []
    hits = 0

    for i in range(len(df)):
        row = df.iloc[i]
        page = row["page_number"]
        state = get_state(row, memory_frame)
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)

        if page in memory_frame:
            hits += 1
        else:
            if len(memory_frame) < FRAME_CAPACITY:
                memory_frame.append(page)
                continue
            with torch.no_grad():
                action = torch.argmax(model(state_tensor)).item()
            memory_frame[action] = page

    return hits / len(df)

# -------------------------------------
# Run Evaluations
fifo_hit_rate = fifo_algorithm(df)
lru_hit_rate = lru_algorithm(df)

print(f"FIFO Hit Rate: {round(fifo_hit_rate, 4)}")
print(f"LRU  Hit Rate: {round(lru_hit_rate, 4)}")

try:
    dqn_hit_rate = dqn_algorithm(df)
    print(f"DQN  Hit Rate: {round(dqn_hit_rate, 4)}")
except Exception as e:
    print("DQN Evaluation Failed:", e)
import matplotlib.pyplot as plt

# -----------------------------
# Visualization
# -----------------------------
algorithms = ["FIFO", "LRU", "DQN"]
hit_rates = [fifo_hit_rate, lru_hit_rate, dqn_hit_rate if 'dqn_hit_rate' in locals() else 0]

plt.figure(figsize=(8, 6))
bars = plt.bar(algorithms, hit_rates, color=["skyblue", "limegreen", "orange"])
plt.ylim(0, 1)
plt.title("Hit Rate Comparison of Page Replacement Algorithms")
plt.ylabel("Hit Rate")

# Add text labels on bars
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.02, f"{yval:.2f}", ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()
