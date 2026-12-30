import io

import chess
import chess.pgn
from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from chess_engine.moves import move_to_index
from chess_engine.search import VALUES, material

DEPTH = 2   # replies checked for every move (use 1 if too slow)
DEEP = 3    # deeper check for captures and checks, to spot sacrifices


class Pgn(BaseModel):
    pgn: str


class Ply(BaseModel):
    fen: str
    move: str


def captured(board, move):
    """Piece type this move captures, or None."""
    if board.is_en_passant(move):
        return chess.PAWN
    return board.piece_type_at(move.to_square) if board.is_capture(move) else None


def ordered(board, moves):
    return sorted(moves, key=lambda m: VALUES.get(captured(board, m), 0), reverse=True)


def search(board, depth, alpha=-10000, beta=10000):
    """(material score for side to move, expected moves)."""
    if board.is_checkmate():
        return -1000 - depth, []
    if board.is_stalemate() or board.is_insufficient_material():
        return 0, []
    if depth <= 0:   # only captures from here
        score = material(board)
        if score >= beta:
            return beta, []
        alpha = max(alpha, score)
        moves = board.generate_legal_captures()
    else:
        moves = board.legal_moves
    line = []
    for move in ordered(board, list(moves)):
        board.push(move)
        score, rest = search(board, depth - 1, -beta, -alpha)
        board.pop()
        score = -score
        if score >= beta:
            return beta, []
        if score > alpha:
            alpha, line = score, [move] + rest
    return alpha, line


def evaluate(board, move, depth):
    board.push(move)
    score, rest = search(board, depth)
    board.pop()
    return -score, [move] + rest


def follow(board, line):
    """Describe a line from the mover's side."""
    temp, me = board.copy(), board.turn
    start = balance = material(board)
    won, lost, lowest = [], [], start
    for move in line:
        piece = captured(temp, move)
        if piece:
            mine = temp.turn == me
            (won if mine else lost).append(chess.piece_name(piece))
            balance += VALUES[piece] if mine else -VALUES[piece]
            lowest = min(lowest, balance)
        temp.push(move)
    return {"moves": board.variation_san(line), "won": won, "lost": lost,
            "sacrifice": start - lowest >= 2 and balance > start}


def trade(info):
    parts = []
    if info["lost"]:
        parts.append("you lose " + ", ".join(info["lost"]))
    if info["won"]:
        parts.append("you win " + ", ".join(info["won"]))
    return " and ".join(parts)


def review_move(engine, board, played):
    policy = engine.forward(engine.judge, board)[0][0]
    results = {m: evaluate(board, m, DEPTH) for m in list(board.legal_moves)}
    shallow = max(results, key=lambda m: results[m][0])
    check = {m for m in results if board.is_capture(m) or board.gives_check(m)}
    check |= {shallow, played}
    deep = {m: evaluate(board, m, DEEP) for m in check}

    best = max(deep, key=lambda m: (deep[m][0], policy[move_to_index(m)].item()))
    best_score, best_line = deep[best]
    score, line = deep[played]
    start = material(board)
    lost = best_score - score
    drop = engine.value(board, best) - engine.value(board, played)
    san, best_san = board.san(played), board.san(best)
    top, mine = follow(board, best_line), follow(board, line)
    mate_missed = best_score >= 900 and score < 900
    allows_mate = score <= -900

    if played == best or (lost <= 0 and drop <= 0.15):
        label = "Best" if played == best else "Good"
    elif mate_missed or allows_mate or lost >= 3:
        label = "Blunder"
    elif lost >= 1 or drop > 0.3:
        label = "Mistake"
    elif drop > 0.15:
        label = "Inaccuracy"
    else:
        label = "Good"

    notes = []
    if played == best:
        if top["sacrifice"]:
            notes.append(f"Brilliant! A sacrifice that pays off: {top['moves']}.")
        elif best_score > start:
            notes.append(f"Great find: {top['moves']}, and {trade(top)}.")
        else:
            notes.append("The engine's first choice.")
    else:
        if allows_mate:
            notes.append(f"Why it's bad: it allows checkmate: {mine['moves']}.")
        elif score < start and lost > 0:
            notes.append(f"Why it's bad: your opponent can play {mine['moves']}, "
                         f"so {trade(mine)}.")
        if mate_missed:
            notes.append(f"You missed checkmate: {top['moves']}.")
        elif lost > 0 and top["sacrifice"]:
            notes.append(f"You missed a brilliant sacrifice, {best_san}: "
                         f"{top['moves']}. In the end {trade(top)}.")
        elif lost > 0 and best_score > start:
            notes.append(f"You missed {best_san}: {top['moves']}, where {trade(top)}.")
        elif lost > 0:
            notes.append(f"{best_san} keeps your material safer: {top['moves']}.")
        else:
            notes.append(f"No material difference found. The network prefers {best_san} "
                         "for position, but it can't say exactly why.")

    return {"label": label, "best": best.uci(), "best_san": best_san,
            "text": " ".join(notes)}


def register(app, engine):
    @app.get("/review")
    def page():
        return FileResponse("frontend/review.html")

    @app.post("/review/load")
    def load(data: Pgn):
        game = chess.pgn.read_game(io.StringIO(data.pgn))
        if game is None or game.errors or not list(game.mainline_moves()):
            raise HTTPException(400, "Could not read that PGN")
        board, plies = game.board(), []
        for move in game.mainline_moves():
            ply = {"fen": board.fen(), "move": move.uci(), "san": board.san(move)}
            board.push(move)
            ply["after"] = board.fen()
            plies.append(ply)
        return {"white": game.headers.get("White", "White"),
                "black": game.headers.get("Black", "Black"), "plies": plies}

    @app.post("/review/move")
    def move(data: Ply):
        board = chess.Board(data.fen)
        played = chess.Move.from_uci(data.move)
        if played not in board.legal_moves:
            raise HTTPException(400, "Illegal move")
        return review_move(engine, board, played)
