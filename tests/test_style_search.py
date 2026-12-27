import chess
from chess_engine.style_search import style_move


def test_no_sacrifice_without_style_preference():
    board = chess.Board("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1")
    probs = lambda b: {m: 0.0 for m in b.legal_moves}
    move = style_move(board, probs, lambda b, m: 0.0)
    assert move == chess.Move.from_uci("d1d5")