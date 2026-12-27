import chess
from chess_engine.search import best_move


def test_takes_hanging_queen():
    board = chess.Board("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1")
    assert best_move(board, lambda m: 0) == chess.Move.from_uci("d1d5")