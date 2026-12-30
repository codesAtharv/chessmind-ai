import random

import chess

from chess_engine.engine import Engine
from chess_engine.moves import move_to_index
from chess_engine.search import best_move

engine = Engine()


def plain(board):
    policy = engine.forward(engine.judge, board)[0][0]
    return best_move(board, lambda m: policy[move_to_index(m)].item())


def opening(seed):
    rng = random.Random(seed)
    board = chess.Board()
    for _ in range(4):
        board.push(rng.choice(list(board.legal_moves)))
    return board


wins = draws = losses = 0
for number in range(6):
    board = opening(number // 2)      # each opening is played from both sides
    style_is_white = number % 2 == 0
    while not board.is_game_over(claim_draw=True) and board.ply() < 150:
        style_turn = board.turn == style_is_white
        board.push(engine.move(board) if style_turn else plain(board))
    result = board.result(claim_draw=True)
    if result in ("*", "1/2-1/2"):
        draws += 1
    elif (result == "1-0") == style_is_white:
        wins += 1
    else:
        losses += 1
    print(f"game {number + 1}: {result}  style W/D/L = {wins}/{draws}/{losses}")