import io

import chess.pgn
from training.pgn_to_positions import rows_from_game


def test_rows_from_game():
    game = chess.pgn.read_game(io.StringIO('[Result "1-0"]\n\n1. e4 e5 1-0'))
    rows = list(rows_from_game(game))
    assert [r[2] for r in rows] == ["e2e4", "e7e5"]
    assert rows[0][0] == rows[1][0]   # same split