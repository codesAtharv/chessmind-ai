import chess

VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
          chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def material(board):
    """Material balance for the side to move."""
    return sum(VALUES[p.piece_type] * (1 if p.color == board.turn else -1)
               for p in board.piece_map().values())


def ordered(board, moves):
    """Most promising captures first."""
    def priority(move):
        victim = board.piece_type_at(move.to_square)
        if victim is None:
            return 0
        return 10 * VALUES[victim] - VALUES[board.piece_type_at(move.from_square)]
    return sorted(moves, key=priority, reverse=True)

def quiesce(board, alpha, beta):
    """Finish all captures before counting material."""
    if board.is_checkmate():
        return -1000
    score = material(board)
    if score >= beta:
        return beta
    alpha = max(alpha, score)
    for move in ordered(board, board.generate_legal_captures()):
        board.push(move)
        score = -quiesce(board, -beta, -alpha)
        board.pop()
        if score >= beta:
            return beta
        alpha = max(alpha, score)
    return alpha


def negamax(board, depth, alpha, beta):
    if board.is_checkmate():
        return -1000 - depth          # prefer faster mates
    if board.is_stalemate() or board.is_insufficient_material():
        return 0
    if depth == 0:
        return quiesce(board, alpha, beta)
    for move in ordered(board, board.legal_moves):
        board.push(move)
        score = -negamax(board, depth - 1, -beta, -alpha)
        board.pop()
        if score >= beta:
            return beta
        alpha = max(alpha, score)
    return alpha


def best_move(board, preference, depth=3):
    """Best material result; the network's preference breaks ties."""
    best, choices = -10000, []
    for move in list(board.legal_moves):
        board.push(move)
        score = -negamax(board, depth, -10000, -(best - 1))
        board.pop()
        if score > best:
            best, choices = score, [move]
        elif score == best:
            choices.append(move)
    return max(choices, key=preference)