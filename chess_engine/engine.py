import torch
import os
from chess_engine.encoder import encode_board
from chess_engine.moves import legal_move_mask, move_to_index
from chess_engine.style_search import style_move
from models.network import ChessNet

ROOT = os.environ.get("MODEL_DIR", "/content/drive/MyDrive/ChessMindAI/checkpoints")


def load(path):
    model = ChessNet()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()


class Engine:
    def __init__(self):
        self.judge = load(f"{ROOT}/v2/best.pt")
        self.style = load(f"{ROOT}/style/style.pt")

    def forward(self, model, board):
        x = torch.from_numpy(encode_board(board)).unsqueeze(0)
        with torch.no_grad():
            return model(x)

    def probs(self, board):
        policy, _ = self.forward(self.style, board)
        mask = torch.from_numpy(legal_move_mask(board))
        p = policy[0].masked_fill(~mask, -1e9).softmax(0)
        return {m: p[move_to_index(m)].item() for m in board.legal_moves}

    def value(self, board, move):
        board.push(move)
        _, v = self.forward(self.judge, board)
        board.pop()
        loss, _, win = v[0].softmax(0).tolist()   # opponent's view
        return loss - win

    def move(self, board):
        return style_move(board, self.probs, self.value)