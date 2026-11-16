"""Student agent: edit ONLY this file."""


from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

def after(board, reserves, player, move):
    """Return (board, reserves) after `player` plays `move`. The originals are not changed."""
    b, r = copy_state(board, reserves)
    execute_move(b, r, player, move)
    return b, r


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    """Wins if it can, avoids moves that let the opponent win next turn, otherwise plays randomly."""

    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.rng = np.random.default_rng()

    def opponent_can_win(self, board, reserves, opponent):
        """Return True if `opponent`, moving next, has a move that wins at once."""
        for reply in get_valid_moves(board, reserves, opponent):
            b, _ = after(board, reserves, opponent, reply)
            if check_winner(b, opponent) == opponent:
                return True
        return False

    def step(self, board, reserves, player, opponent):
        """Return a winning move, else a random safe move, else any legal move."""
        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return None
        safe = []
        for move in moves:
            b, r = after(board, reserves, player, move)
            winner = check_winner(b, player)
            if winner == player:
                return move
            if winner == opponent:
                continue                    # lifting this piece uncovered the opponent's line
            if not self.opponent_can_win(b, r, opponent):
                safe.append(move)
        pool = safe or moves                # every move loses: play any of them
        return pool[int(self.rng.integers(len(pool)))]

