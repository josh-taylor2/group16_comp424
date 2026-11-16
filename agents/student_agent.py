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
    """Plays a winning move if there is one, otherwise a random legal move."""

    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.rng = np.random.default_rng()

    def step(self, board, reserves, player, opponent):
        """Return a move that wins now, or a random legal move."""
        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return None
        for move in moves:
            b, _ = after(board, reserves, player, move)
            if check_winner(b, player) == player:
                return move
        return moves[int(self.rng.integers(len(moves)))]
