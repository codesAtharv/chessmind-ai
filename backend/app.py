import chess
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from chess_engine.engine import Engine

app = FastAPI(title="ChessMind AI")
engine = Engine()


class Position(BaseModel):
    fen: str


@app.post("/move")
def move(position: Position):
    try:
        board = chess.Board(position.fen)
    except ValueError:
        raise HTTPException(400, "Invalid FEN")
    if not board.is_valid() or board.is_game_over():
        raise HTTPException(400, "No move possible in this position")
    reply = engine.move(board)
    san = board.san(reply)
    board.push(reply)
    return {"move": reply.uci(), "san": san, "fen": board.fen(),
            "game_over": board.is_game_over()}