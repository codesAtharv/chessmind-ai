import csv
import sys

import chess.pgn

from chess_engine.engine import Engine
from chess_engine.moves import move_to_index
from chess_engine.search import negamax


def analyse(engine, board, played):
    policy = engine.forward(engine.judge, board)[0][0]
    scores = {}
    for move in list(board.legal_moves):
        board.push(move)
        scores[move] = -negamax(board, 2, -10000, 10000)
        board.pop()
    best = max(scores, key=lambda m: (scores[m], policy[move_to_index(m)].item()))

    lost = scores[best] - scores[played]
    before = engine.value(board, best)
    after = engine.value(board, played)
    drop = before - after

    if played == best:
        label = "best"
    elif lost >= 3:
        label = "blunder"
    elif lost >= 1 or drop > 0.3:
        label = "mistake"
    elif drop > 0.15:
        label = "inaccuracy"
    else:
        label = "good"
    reason = f"loses about {lost} points of material" if lost > 0 else ""
    return [board.san(played), board.san(best), label,
            round(before, 2), round(after, 2), reason]


def main(source, target):
    engine = Engine()
    with open(source, errors="replace") as f:
        game = chess.pgn.read_game(f)
    board = game.board()
    with open(target, "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["fen", "played", "best", "label",
                         "eval_best", "eval_played", "reason"])
        for move in game.mainline_moves():
            row = analyse(engine, board, move)
            writer.writerow([board.fen()] + row)
            if row[2] in ("mistake", "blunder"):
                print(f"{board.fullmove_number}. {row[0]}: {row[2]}, "
                      f"better was {row[1]} {row[5]}")
            board.push(move)
    print("Saved", target)


if __name__ == "__main__":
    main(*sys.argv[1:3])