import argparse
import csv
import gzip
import hashlib

import chess.pgn

FIELDS = ["split", "fen", "move", "result", "white", "black",
          "white_elo", "black_elo"]
RESULTS = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}


def split_for(game_id: str) -> str:
    """All positions of one game go into the same split."""
    bucket = int(hashlib.md5(game_id.encode()).hexdigest(), 16) % 100
    return "train" if bucket < 90 else "val" if bucket < 95 else "test"


def rows_from_game(game):
    h = game.headers
    moves = list(game.mainline_moves())
    game_id = h.get("White", "") + h.get("Black", "") + " ".join(m.uci() for m in moves)
    split = split_for(game_id)
    board = game.board()
    for move in moves:
        yield [split, board.fen(), move.uci(), RESULTS[h["Result"]],
               h.get("White"), h.get("Black"),
               h.get("WhiteElo"), h.get("BlackElo")]
        board.push(move)


def strong_enough(headers, min_elo):
    elos = [headers.get("WhiteElo", ""), headers.get("BlackElo", "")]
    return all(e.isdigit() and int(e) >= min_elo for e in elos)


def open_pgn(path):
    if path.endswith(".zst"):
        import zstandard
        return zstandard.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8", errors="replace")


def convert(source, target, max_games, min_elo):
    kept = 0
    with open_pgn(source) as pgn, gzip.open(target, "wt", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(FIELDS)
        while kept < max_games:
            game = chess.pgn.read_game(pgn)
            if game is None:
                break
            if (game.errors or game.headers.get("Result") not in RESULTS
                    or not strong_enough(game.headers, min_elo)):
                continue
            writer.writerows(rows_from_game(game))
            kept += 1
    print(f"Saved {kept} games to {target}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("target")
    p.add_argument("--max-games", type=int, default=5000)
    p.add_argument("--min-elo", type=int, default=1800)
    a = p.parse_args()
    convert(a.source, a.target, a.max_games, a.min_elo)