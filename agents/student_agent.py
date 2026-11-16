"""Student agent for Goblet Gobblers.

Iteration 4: an evaluation function. Instead of choosing among the safe moves at random, the
agent scores the board after each one and plays the best.

The evaluation looks at every winning line that does not go through the blocked square. A line
where only one player has pieces on top is worth more the more of it they hold. Lines where both
players have pieces are worth nothing to either of them.
"""
from __future__ import annotations

from agents.agent import Agent
from constants import OBSTACLE, WIN_LENGTH
from helpers import LINES, get_valid_moves, execute_move, check_winner, copy_state, top_view
from store import register_agent


LINE_SCORE = (0, 1, 5, 25, 0)   # value of a line by how many of its cells one player holds


def after(board, reserves, player, move):
    """Return (board, reserves) after `player` plays `move`. The originals are not changed."""
    b, r = copy_state(board, reserves)
    execute_move(b, r, player, move)
    return b, r


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    """Wins if it can, skips losing moves, and picks the safe move the evaluation likes best."""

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

    def opponent_can_win(self, board, reserves, opponent):
        """Return True if `opponent`, moving next, has a move that wins at once."""
        for reply in get_valid_moves(board, reserves, opponent):
            b, _ = after(board, reserves, opponent, reply)
            if check_winner(b, opponent) == opponent:
                return True
        return False

    def step(self, board, reserves, player, opponent):
        """Return a winning move, else the best-scoring safe move, else any legal move."""
        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return None
        best_move, best_score = None, None
        for move in moves:
            b, r = after(board, reserves, player, move)
            winner = check_winner(b, player)
            if winner == player:
                return move
            if winner == opponent or self.opponent_can_win(b, r, opponent):
                continue
            score = self.evaluate(b, player)
            if best_score is None or score > best_score:
                best_move, best_score = move, score
        return best_move if best_move is not None else moves[0]
