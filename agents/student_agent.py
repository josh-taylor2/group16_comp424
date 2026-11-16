"""Student agent: edit ONLY this file."""


from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    """Plays a random legal move."""

    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.rng = np.random.default_rng()

    def step(self, board, reserves, player, opponent):
        """Return a random legal move for `player`."""
        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return None
        return moves[int(self.rng.integers(len(moves)))]