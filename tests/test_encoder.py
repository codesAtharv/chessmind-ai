import chess
from chess_engine.encoder import encode_board


def test_start_position():
    x = encode_board(chess.Board())
    assert x.shape == (18, 8, 8)
    assert x[:12].sum() == 32          # 32 pieces
    assert x[12:17].sum() == 5 * 64    # White to move, all castling rights
    assert x[17].sum() == 0


def test_after_e4():
    board = chess.Board()
    board.push_san("e4")
    x = encode_board(board)
    assert x[0, 3, 4] == 1             # white pawn on e4
    assert x[12].sum() == 0            # Black to move
    assert x[17, 2, 4] == 1            # en passant square e3