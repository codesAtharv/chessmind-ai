import chess
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
import os
from datetime import datetime

import chess.pgn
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
    san = board.san(move)      # must come BEFORE push
    board.push(move)
    return {"fen": board.fen(), "san": san}

class GameMoves(BaseModel):
    moves: list[str]


@app.post("/save")
def save(data: GameMoves):
    board = chess.Board()
    for san in data.moves:
        board.push_san(san)
    game = chess.pgn.Game.from_board(board)
    game.headers["White"] = "Atharv"
    game.headers["Black"] = "ChessMind AI"
    os.makedirs("data/games", exist_ok=True)
    path = f"data/games/{datetime.now():%Y%m%d_%H%M%S}.pgn"
    with open(path, "w") as f:
        print(game, file=f)
    return {"path": path}
    
from backend.review import register
register(app, engine)