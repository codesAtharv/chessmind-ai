import csv
import io
import sys
from collections import Counter

import chess.pgn
import requests

from chess_engine.engine import Engine
from game_analysis.analyse import analyse

HEADERS = {"User-Agent": "ChessMindAI student project"}


def get_json(url):
    response = requests.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()
    return response.json()


def recent_games(user, count):
    url = f"https://api.chess.com/pub/player/{user.lower()}/games/archives"
    found = []
    for month in reversed(get_json(url)["archives"]):
        for g in reversed(get_json(month)["games"]):
            if g.get("rules") == "chess" and "pgn" in g:
                found.append(g["pgn"])
                if len(found) == count:
                    return found
    return found


def phase(board):
    pieces = sum(p.piece_type not in (chess.PAWN, chess.KING)
                 for p in board.piece_map().values())
    if pieces <= 6:
        return "endgame"
    return "opening" if board.fullmove_number <= 10 else "middlegame"


def main(user, target, count=5):
    engine = Engine()
    problems, moves = Counter(), Counter()
    with open(target, "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["game", "phase", "fen", "played", "best",
                         "label", "eval_best", "eval_played", "reason"])
        for number, pgn in enumerate(recent_games(user, int(count)), 1):
            game = chess.pgn.read_game(io.StringIO(pgn))
            mine = game.headers["White"].lower() == user.lower()
            board = game.board()
            for move in game.mainline_moves():
                if board.turn == mine:
                    stage = phase(board)
                    row = analyse(engine, board, move)
                    writer.writerow([number, stage, board.fen()] + row)
                    moves[stage] += 1
                    if row[2] in ("mistake", "blunder"):
                        problems[stage] += 1
                board.push(move)
            print("Analysed game", number)
    for stage, total in moves.items():
        print(f"{stage}: {problems[stage]} errors in {total} moves "
              f"({100 * problems[stage] / total:.0f}%)")


if __name__ == "__main__":
    main(*sys.argv[1:])