import chess
import numpy as np

DIRECTIONS = [(0, 1), (1, 1), (1, 0), (1, -1),
              (0, -1), (-1, -1), (-1, 0), (-1, 1)]
KNIGHT = [(1, 2), (2, 1), (2, -1), (1, -2),
          (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
UNDERPROMOTIONS = [chess.KNIGHT, chess.BISHOP, chess.ROOK]
NUM_MOVES = 64 * 73


def move_to_index(move: chess.Move) -> int:
    df = chess.square_file(move.to_square) - chess.square_file(move.from_square)
    dr = chess.square_rank(move.to_square) - chess.square_rank(move.from_square)

    if move.promotion in UNDERPROMOTIONS:
        plane = 64 + UNDERPROMOTIONS.index(move.promotion) * 3 + (df + 1)
    elif (df, dr) in KNIGHT:
        plane = 56 + KNIGHT.index((df, dr))
    else:
        distance = max(abs(df), abs(dr))
        direction = DIRECTIONS.index((df // distance, dr // distance))
        plane = direction * 7 + distance - 1

    return move.from_square * 73 + plane


def legal_move_mask(board: chess.Board) -> np.ndarray:
    """True at every index that is a legal move in this position."""
    mask = np.zeros(NUM_MOVES, dtype=bool)
    for move in board.legal_moves:
        mask[move_to_index(move)] = True
    return mask