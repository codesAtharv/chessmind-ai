import chess
import chess.svg
import torch
from IPython.display import SVG, display
from chess_engine.search import best_move

from chess_engine.encoder import encode_board
from chess_engine.moves import legal_move_mask, move_to_index
from models.network import ChessNet


def ai_move(model, board):
    x = torch.from_numpy(encode_board(board)).unsqueeze(0)
    with torch.no_grad():
        policy, _ = model(x)
    mask = torch.from_numpy(legal_move_mask(board))
    policy = policy[0].masked_fill(~mask, -1e9)
    return best_move(board, lambda m: policy[move_to_index(m)].item())


def play(weights):
    model = ChessNet()
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    board = chess.Board()   # you are White

    while not board.is_game_over():
        display(SVG(chess.svg.board(board, size=350)))
        text = input("Your move (e.g. e4, Nf3) or quit: ").strip()
        if text == "quit":
            break
        try:
            board.push_san(text)
        except ValueError:
            print("Illegal or unclear move, try again")
            continue
        if not board.is_game_over():
            move = ai_move(model, board)
            print("AI plays", board.san(move))
            board.push(move)

    display(SVG(chess.svg.board(board, size=350)))
    print("Result:", board.result())