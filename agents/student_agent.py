"""Student agent for Goblet Gobblers.

Depth-2 negamax with alpha-beta pruning. Leaf positions are scored by
counting open lines; wins are scored above any evaluation.
"""
from __future__ import annotations

from agents.agent import Agent
from constants import OBSTACLE, WIN_LENGTH
from helpers import LINES, get_valid_moves, execute_move, check_winner, copy_state, top_view
from store import register_agent


LINE_SCORE = (0, 1, 5, 25, 0)   # value of a line by how many of its cells one player holds
WIN_SCORE = 10_000              # bigger than any evaluation
INFINITY = 10 * WIN_SCORE
SEARCH_DEPTH = 2                # plies: our move, then the opponent's reply


def after(board, reserves, player, move):
    """Return (board, reserves) after `player` plays `move`. The originals are not changed."""
    b, r = copy_state(board, reserves)
    execute_move(b, r, player, move)
    return b, r


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    """Two-ply alpha-beta search with a line-counting evaluation."""

    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"

    def evaluate(self, board, player):
        """Score the board for `player`: positive is good for `player`, negative is bad."""
        owners = top_view(board)[0].tolist()
        opponent = 3 - player
        score = 0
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
        """Return the value for `player` of playing `move`, searching `depth` plies in total."""
        b, r = after(board, reserves, player, move)
        winner = check_winner(b, player)
        if winner == player:
            return WIN_SCORE
        if winner:
            return -WIN_SCORE               # the move uncovered the opponent's line
        if depth <= 1:
            return self.evaluate(b, player)
        return -self.negamax(b, r, 3 - player, depth - 1, -beta, -alpha)

    def negamax(self, board, reserves, player, depth, alpha, beta):
        """Return the value of the position for `player`, who is about to move."""
        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return -WIN_SCORE               # no legal move loses (rule 30)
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

    def step(self, board, reserves, player, opponent):
        """Return the move with the best two-ply search value."""
        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return None
        best_move, alpha = moves[0], -INFINITY
        for move in moves:
            score = self.score_move(board, reserves, player, move, SEARCH_DEPTH, alpha, INFINITY)
            if score > alpha:
                best_move, alpha = move, score
        return best_move
