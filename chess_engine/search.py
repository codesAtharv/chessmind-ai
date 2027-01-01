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

def endgame_bonus(board):
    others = [p for p in board.piece_map().values()
              if p.piece_type not in (chess.PAWN, chess.KING)]
    if len(others) > 3:
        return 0
    bonus, m = 0, material(board)
    if abs(m) >= 3:   # push the weaker king to the edge, bring yours closer
        loser = (not board.turn) if m > 0 else board.turn
        lk, wk = board.king(loser), board.king(not loser)
        f, r = chess.square_file(lk), chess.square_rank(lk)
        edge = max(3 - f, f - 4) + max(3 - r, r - 4)
        bonus = 0.08 * edge + 0.04 * (7 - chess.square_distance(lk, wk))
        bonus = bonus if m > 0 else -bonus
    for square, p in board.piece_map().items():
        if p.piece_type == chess.PAWN:   # encourage passing forward
            rank = chess.square_rank(square)
            step = rank if p.color else 7 - rank
            bonus += 0.03 * step if p.color == board.turn else -0.03 * step
    return bonus

def quiesce(board, alpha, beta):
    """Finish all captures before counting material."""
    if board.is_checkmate():
        return -1000
    score = material(board)+ endgame_bonus(board)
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
    if board.is_repetition(2):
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

