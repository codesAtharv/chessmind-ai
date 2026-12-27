import chess
from chess_engine.moves import legal_move_mask


def test_start_position():
    assert legal_move_mask(chess.Board()).sum() == 20


def test_promotions_are_unique():
    board = chess.Board("r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1")
    assert legal_move_mask(board).sum() == board.legal_moves.count()