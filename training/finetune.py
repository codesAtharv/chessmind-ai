import os
import re
import sys

import pandas as pd
import torch
from torch.utils.data import DataLoader

from models.network import ChessNet
from training.train import Positions, run

data, base, out = sys.argv[1:4]
df = pd.read_csv(data)


def is_tal(name):
    return "tal" in re.findall(r"[a-z]+", str(name).lower())


white_to_move = df.fen.str.split().str[1] == "w"
df = df[df.white.map(is_tal).where(white_to_move, df.black.map(is_tal))]
print("Tal's own moves:", len(df))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
train = DataLoader(Positions(df[df.split == "train"]), 256, shuffle=True, num_workers=2)
val = DataLoader(Positions(df[df.split == "val"]), 256, num_workers=2)

model = ChessNet().to(device)
model.load_state_dict(torch.load(base, map_location=device))
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)   # small steps: keep what it knows
scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

os.makedirs(os.path.dirname(out), exist_ok=True)
start = run(model, val, device)
print("before", start)
best = start["loss"]
torch.save(model.state_dict(), out)

for epoch in range(1, 6):
    run(model, train, device, opt, scaler)
    result = run(model, val, device)
    print("epoch", epoch, result)
    if result["loss"] < best:
        best = result["loss"]
        torch.save(model.state_dict(), out)