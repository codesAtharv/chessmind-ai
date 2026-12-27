import chess
import numpy as np


def encode_board(board: chess.Board) -> np.ndarray:
    """Return an 18x8x8 array. Row 0 is rank 1, column 0 is file a."""
    planes = np.zeros((18, 8, 8), dtype=np.float32)

    # Planes 0-5: white P N B R Q K. Planes 6-11: the same for black.
    for square, piece in board.piece_map().items():
        offset = 0 if piece.color == chess.WHITE else 6
        plane = offset + piece.piece_type - 1
        planes[plane, chess.square_rank(square), chess.square_file(square)] = 1

    # Plane 12: all ones if White is to move
    if board.turn == chess.WHITE:
        planes[12] = 1

    # Planes 13-16: castling rights
    for i, color in enumerate([chess.WHITE, chess.BLACK]):
        planes[13 + 2 * i] = board.has_kingside_castling_rights(color)
        planes[14 + 2 * i] = board.has_queenside_castling_rights(color)

    # Plane 17: en passant square
    if board.ep_square is not None:
        rank = chess.square_rank(board.ep_square)
        file = chess.square_file(board.ep_square)
        planes[17, rank, file] = 1

    return planes