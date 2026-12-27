import chess
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from chess_engine.engine import Engine

app = FastAPI(title="ChessMind AI")
engine = Engine()


class Position(BaseModel):
    fen: str


class UserMove(Position):
    move: str


@app.get("/")
def home():
    return FileResponse("frontend/index.html")


@app.post("/move")
def move(position: Position):
    board = chess.Board(position.fen)
    if not board.is_valid() or board.is_game_over():
        raise HTTPException(400, "No move possible in this position")
    reply = engine.move(board)
    san = board.san(reply)
    board.push(reply)
    return {"san": san, "fen": board.fen()}


@app.post("/legal")
def legal(position: Position):
    board = chess.Board(position.fen)
    return {"moves": [m.uci() for m in board.legal_moves],
            "over": board.is_game_over(), "result": board.result()}


@app.post("/apply")
def apply(data: UserMove):
    board = chess.Board(data.fen)
    move = chess.Move.from_uci(data.move)
    if move not in board.legal_moves:
        raise HTTPException(400, "Illegal move")
    board.push(move)
    return {"fen": board.fen()}