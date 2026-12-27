import argparse
import json
import os

import chess
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from chess_engine.encoder import encode_board
from chess_engine.moves import legal_move_mask, move_to_index
from models.network import ChessNet


class Positions(Dataset):
    def __init__(self, frame):
        self.rows = list(zip(frame.fen, frame.move, frame.result))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        fen, move, result = self.rows[i]
        board = chess.Board(fen)
        # value from the side to move: 0 = loss, 1 = draw, 2 = win
        value = (result if board.turn else -result) + 1
        return (torch.from_numpy(encode_board(board)),
                torch.from_numpy(legal_move_mask(board)),
                move_to_index(chess.Move.from_uci(move)), int(value))


def run(model, loader, device, opt=None, scaler=None):
    model.train(opt is not None)
    total = loss_sum = move_hits = value_hits = 0
    for x, mask, move, value in loader:
        x, mask = x.to(device), mask.to(device)
        move, value = move.to(device), value.to(device)
        with torch.set_grad_enabled(opt is not None):
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                policy, v = model(x)
            policy = policy.float().masked_fill(~mask, -1e9)   # legal moves only
            loss = F.cross_entropy(policy, move) + F.cross_entropy(v.float(), value)
        if opt:
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        n = len(x)
        total += n
        loss_sum += loss.item() * n
        move_hits += (policy.argmax(1) == move).sum().item()
        value_hits += (v.argmax(1) == value).sum().item()
    return {"loss": loss_sum / total, "move_acc": move_hits / total,
            "value_acc": value_hits / total}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        gpu = torch.cuda.get_device_properties(0)
        print(gpu.name, f"{gpu.total_memory / 1e9:.1f} GB")

    df = pd.read_csv(a.data, usecols=["split", "fen", "move", "result"], nrows=a.limit)
    loaders = {s: DataLoader(Positions(df[df.split == s]), a.batch_size,
                             shuffle=s == "train", num_workers=2)
               for s in ["train", "val"]}

    model = ChessNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    os.makedirs(a.out, exist_ok=True)
    last = os.path.join(a.out, "last.pt")
    state = {"epoch": 0, "best": float("inf"), "history": []}
    if os.path.exists(last):   # resume after a disconnect
        saved = torch.load(last, map_location=device)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        state = saved["state"]
        print("Resuming after epoch", state["epoch"])

    for epoch in range(state["epoch"] + 1, a.epochs + 1):
        train = run(model, loaders["train"], device, opt, scaler)
        val = run(model, loaders["val"], device)
        print(f"epoch {epoch}\n  train {train}\n  val   {val}")
        state["epoch"] = epoch
        state["history"].append({"train": train, "val": val})
        if val["loss"] < state["best"]:
            state["best"] = val["loss"]
            torch.save(model.state_dict(), os.path.join(a.out, "best.pt"))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "state": state}, last)
        with open(os.path.join(a.out, "history.json"), "w") as f:
            json.dump({"config": vars(a), "history": state["history"]}, f, indent=2)


if __name__ == "__main__":
    main()