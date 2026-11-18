"""Student agent for Goblet Gobblers: alpha-beta search with iterative deepening.

How our agent picks a move:
  1. Search depth 1, 2, 3, ... with negamax and alpha-beta pruning, until about 60% of the
     2-second limit is used, and play the best move from the deepest search that finished.
  2. Search moves in a sensible order: the previous depth's best move first at the root, then
     larger pieces before smaller ones, so alpha-beta prunes more.
  3. Score wins by how soon they happen, so the agent wins as fast as it can and, when it is
     losing, holds out as long as it can.
  4. Score other positions by counting open lines: a line through the blocked square is
     ignored, and a line only one player is on is worth more the more of it they hold. A small
     bonus goes to large pieces on top, because nothing can cover them.

faster wins, the large-piece bonus, and final cleanup.
"""
from __future__ import annotations

import time

from agents.agent import Agent
from constants import LARGE, OBSTACLE, STEP_TIME_LIMIT, WIN_LENGTH
from helpers import LINES, get_valid_moves, execute_move, check_winner, copy_state, top_view
from store import register_agent


LINE_SCORE = (0, 1, 5, 25, 0)   # value of a line by how many of its cells one player holds
LARGE_BONUS = 2                 # per large piece on top: it can never be covered
WIN_SCORE = 10_000              # bigger than any evaluation
INFINITY = 10 * WIN_SCORE
TIME_BUDGET = 0.6 * STEP_TIME_LIMIT   # leave a safety margin under the 2 s limit
MAX_DEPTH = 10


class TimeUp(Exception):
    """Raised inside the search when the time budget for this move is spent."""


def after(board, reserves, player, move):
    """Return (board, reserves) after `player` plays `move`. The originals are not changed."""
    b, r = copy_state(board, reserves)
    execute_move(b, r, player, move)
    return b, r

def ordered_moves(board, reserves, player):
    """Return the legal moves of `player`, larger pieces first."""
    moves = get_valid_moves(board, reserves, player)
    moves.sort(key=lambda move: move.size, reverse=True)
    return moves


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    """Alpha-beta search with iterative deepening, move ordering and a line-counting evaluation."""

    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.deadline = 0.0

    def evaluate(self, board, player):
        """Score the board for `player`: positive is good for `player`, negative is bad."""
        owners, sizes = top_view(board)
        opponent = 3 - player
        large_on_top = sizes == LARGE
        score = LARGE_BONUS * (int((large_on_top & (owners == player)).sum())
                               - int((large_on_top & (owners == opponent)).sum()))
        owners = owners.tolist()
        for line in LINES[WIN_LENGTH]:
            cells = [owners[r][c] for r, c in line]
            if OBSTACLE in cells:
                continue                    # this line can never be completed
            mine = cells.count(player)
            theirs = cells.count(opponent)
            if theirs == 0:
                score += LINE_SCORE[mine]
            if mine == 0:
                score -= LINE_SCORE[theirs]
        return score

    def score_move(self, board, reserves, player, move, depth, alpha, beta):
        """Return the value for `player` of playing `move`, searching `depth` plies in total.

        A win found with more depth left is a sooner win, so it scores higher (WIN_SCORE + depth).
        """
        b, r = after(board, reserves, player, move)
        winner = check_winner(b, player)
        if winner == player:
            return WIN_SCORE + depth
        if winner:
            return -WIN_SCORE - depth       # the move uncovered the opponent's line
        if depth <= 1:
            return self.evaluate(b, player)
        return -self.negamax(b, r, 3 - player, depth - 1, -beta, -alpha)

    def negamax(self, board, reserves, player, depth, alpha, beta):
        """Return the value of the position for `player`, who is about to move.

        Negamax: a child's value is negated, because what is good for one player is bad for the
        other. Raises TimeUp when the time budget is spent.
        """
        if time.perf_counter() > self.deadline:
            raise TimeUp
        moves = ordered_moves(board, reserves, player)
        if not moves:
            return -WIN_SCORE - depth       # no legal move loses (rule 30)
        best = -INFINITY
        for move in moves:
            score = self.score_move(board, reserves, player, move, depth, alpha, beta)
            if score > best:
                best = score
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break                       # the opponent will never allow this line of play
        return best

    def search_root(self, board, reserves, player, moves, depth):
        """Search every root move to `depth` plies; return (best move, its score)."""
        best_move, alpha = moves[0], -INFINITY
        for move in moves:
            score = self.score_move(board, reserves, player, move, depth, alpha, INFINITY)
            if score > alpha:
                best_move, alpha = move, score
        return best_move, alpha

    def step(self, board, reserves, player, opponent):
        """Return the best move found by searching deeper and deeper until time runs out."""
        self.deadline = time.perf_counter() + TIME_BUDGET
        moves = ordered_moves(board, reserves, player)
        if not moves:
            return None
        best_move = moves[0]
        for depth in range(1, MAX_DEPTH + 1):
            try:
                move, score = self.search_root(board, reserves, player, moves, depth)
            except TimeUp:
                break                       # keep the result of the last finished depth
            best_move = move
            if abs(score) >= WIN_SCORE:
                break  # a forced win or loss was found; deeper won't change it
            #search the best move so far first next time: it usually stays the best.
            moves.remove(best_move)
            moves.insert(0, best_move)
        return best_move
