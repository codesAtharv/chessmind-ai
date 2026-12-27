from chess_engine.search import negamax


def style_move(board, probs, value, depth=2, max_sacrifice=3,
               min_prob=0.10, max_drop=0.15):
    """probs(board) -> {move: probability} from the style model.
    value(board, move) -> -1..1 for the player making the move."""
    scores = {}
    for move in list(board.legal_moves):
        board.push(move)
        scores[move] = -negamax(board, depth, -10000, 10000)
        board.pop()

    best = max(scores.values())
    p = probs(board)
    safe = [m for m in scores if scores[m] == best]
    if best >= 900:                       # forced mate: just play it
        return max(safe, key=p.get)

    safe_value = max(value(board, m) for m in safe)
    sacrifices = [
        m for m in scores
        if best - max_sacrifice <= scores[m] < best
        and p[m] >= min_prob
        and value(board, m) >= safe_value - max_drop
    ]
    return max(safe + sacrifices, key=p.get)