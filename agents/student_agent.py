from __future__ import annotations

import time

from agents.agent import Agent
from constants import (ALLOW_MOVES, BOARD_SIZE, LARGE, MAX_PLIES, MEDIUM, OBSTACLE, SMALL,
                       STEP_TIME_LIMIT, WIN_LENGTH)
from helpers import LINES, Move, random_move
from store import register_agent


TIME_BUDGET = 0.65 * STEP_TIME_LIMIT
MAX_DEPTH = 20
TABLE_LIMIT = 400_000
CLOCK_EVERY = 512
WIN_SCORE = 100_000
WIN_BOUND = WIN_SCORE - 1000
LINE_SCORE = (0, 1, 6, 30, 900)
LARGE_BONUS = 4
EXACT, LOWER_BOUND, UPPER_BOUND = 0, 1, 2
THREAT_AGAINST = 3000
DOUBLE_THREAT = 300
SINGLE_THREAT = 40
MAX_EXTENSIONS = 1
ALL_CELLS = (1 << (BOARD_SIZE * BOARD_SIZE)) - 1
NO_MOVE = -1                    # the packed move 0 is a real move


def build_cells_of():
    """Return, for every mask, the tuple of cell numbers it contains, in order."""
    table = [()] * (ALL_CELLS + 1)
    for mask in range(1, ALL_CELLS + 1):
        lowest = mask & -mask
        table[mask] = (lowest.bit_length() - 1,) + table[mask ^ lowest]
    return table


def unpack(move):
    source = (move & 31) - 1
    return Move(None if source < 0 else divmod(source, BOARD_SIZE),
                divmod((move >> 5) & 15, BOARD_SIZE),
                move >> 9)


class TimeUp(Exception):
    pass


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    cells_of = ()

    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        if not StudentAgent.cells_of:
            StudentAgent.cells_of = build_cells_of()
        self.pieces = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]    # pieces[player][size], row 0 unused
        self.reserve = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        self.free_cells = ALL_CELLS
        self.obstacle = -2
        self.live_lines = ()
        self.lines_through = ()
        self.table = {}
        self.eval_cache = {}
        self.killers = [[NO_MOVE, NO_MOVE] for _ in range(MAX_PLIES + 32)]
        self.history = [0] * 1536
        self.calls = 0
        self.deadline = 0.0
        self.nodes = 0
        self.extensions = 0
        self.best_move = NO_MOVE
        self.root_score = 0
        self.depth_reached = 0

    def set_up_lines(self, obstacle):
        self.obstacle = obstacle
        self.free_cells = ALL_CELLS if obstacle < 0 else ALL_CELLS ^ (1 << obstacle)
        live = []
        for line in LINES[WIN_LENGTH]:
            mask = 0
            for row, column in line:
                mask |= 1 << (row * BOARD_SIZE + column)
            if obstacle < 0 or not mask & (1 << obstacle):
                live.append(mask)
        self.live_lines = tuple(live)
        self.lines_through = tuple(tuple(line for line in live if line & (1 << cell))
                                   for cell in range(BOARD_SIZE * BOARD_SIZE))

    def load(self, board, reserves):
        grid = board.tolist()
        counts = reserves.tolist()
        for player in (1, 2):
            for size in (SMALL, MEDIUM, LARGE):
                self.pieces[player][size] = 0
                self.reserve[player][size] = counts[player][size]
        obstacle = -1
        for cell in range(BOARD_SIZE * BOARD_SIZE):
            row, column = divmod(cell, BOARD_SIZE)
            stack = grid[row][column]
            if stack[0] == OBSTACLE:
                obstacle = cell
                continue
            for size in (SMALL, MEDIUM, LARGE):
                owner = stack[size]
                if owner:
                    self.pieces[owner][size] |= 1 << cell
        if obstacle != self.obstacle:
            self.set_up_lines(obstacle)

    def moves_for(self, player):
        mine = self.pieces[player]
        room, covered = self.landing_mask()
        reserve = self.reserve[player]
        cells_of = self.cells_of
        moves = []
        for size in (LARGE, MEDIUM, SMALL):
            destinations = cells_of[room[size]]
            packed_size = size << 9
            if reserve[size]:
                for destination in destinations:
                    moves.append((destination << 5) | packed_size)
            if not ALLOW_MOVES:
                continue
            for source in cells_of[mine[size] & ~covered[size]]:
                packed_source = source + 1
                for destination in destinations:
                    moves.append(packed_source | (destination << 5) | packed_size)
        return moves

    def landing_mask(self):
        """Return (room, covered), each a tuple indexed by size."""
        p1, p2 = self.pieces[1], self.pieces[2]
        at_small = p1[SMALL] | p2[SMALL]
        at_medium = p1[MEDIUM] | p2[MEDIUM]
        at_large = p1[LARGE] | p2[LARGE]
        free = self.free_cells
        room = (free & ~(at_small | at_medium | at_large),
                free & ~(at_medium | at_large),
                free & ~at_large)
        covered = (at_medium | at_large, at_large, 0)
        return room, covered

    def play(self, player, move):
        size = move >> 9
        self.pieces[player][size] ^= 1 << ((move >> 5) & 15)
        source = (move & 31) - 1
        if source < 0:
            self.reserve[player][size] -= 1
        else:
            self.pieces[player][size] ^= 1 << source

    def take_back(self, player, move):
        size = move >> 9
        self.pieces[player][size] ^= 1 << ((move >> 5) & 15)
        source = (move & 31) - 1
        if source < 0:
            self.reserve[player][size] += 1
        else:
            self.pieces[player][size] ^= 1 << source

    def top_masks(self):
        first = self.pieces[1]
        second = self.pieces[2]
        large = first[LARGE] | second[LARGE]
        medium = first[MEDIUM] | second[MEDIUM]
        open_medium = ~large
        open_small = ~(large | medium)
        return (first[LARGE] | (first[MEDIUM] & open_medium) | (first[SMALL] & open_small),
                second[LARGE] | (second[MEDIUM] & open_medium) | (second[SMALL] & open_small))

    def winner_after(self, player, move):
        """Return the winner right after `player` played `move`, or 0 if nobody has a line."""
        first, second = self.top_masks()
        mine, theirs = (first, second) if player == 1 else (second, first)
        source = (move & 31) - 1
        if source >= 0:
            for line in self.lines_through[source]:
                if theirs & line == line:
                    return 3 - player
        for line in self.lines_through[(move >> 5) & 15]:
            if mine & line == line:
                return player
        return 0

    def evaluate(self, player):
        """Score the position for `player`: higher is better."""
        first, second = self.top_masks()
        mine, theirs = (first, second) if player == 1 else (second, first)
        room, covered = self.landing_mask()
        my_size = self.largest_piece_available(player, covered)
        their_size = self.largest_piece_available(3 - player, covered)
        my_room = room[my_size] if my_size >= 0 else 0
        their_room = room[their_size] if their_size >= 0 else 0

        my_gap = ~mine & ~my_room
        their_gap = ~theirs & ~their_room

        score = 0
        my_threats = 0
        their_threats = 0
        for line in self.live_lines:
            ours = mine & line
            yours = theirs & line
            n_ours = ours.bit_count()
            n_yours = yours.bit_count()
            if not (line & my_gap):
                score += LINE_SCORE[n_ours] >> n_yours
            if not (line & their_gap):
                score -= LINE_SCORE[n_yours] >> n_ours
            if n_ours == 3:
                cell = line & ~ours
                if self.can_take(player, cell, line, room, covered):
                    my_threats |= cell
            if n_yours == 3:
                cell = line & ~yours
                if self.can_take(3 - player, cell, line, room, covered):
                    their_threats |= cell
        if their_threats:
            return score - THREAT_AGAINST
        if my_threats & (my_threats - 1):
            score += DOUBLE_THREAT
        elif my_threats:
            score += SINGLE_THREAT
        return score + LARGE_BONUS * (self.pieces[player][LARGE].bit_count()
                                      - self.pieces[3 - player][LARGE].bit_count())

    def largest_piece_available(self, player, covered):
        reserve = self.reserve[player]
        mine = self.pieces[player]
        for size in (LARGE, MEDIUM, SMALL):
            if reserve[size] or mine[size] & ~covered[size]:
                return size
        return -1

    def can_take(self, player, cell, line, room, covered):
        """Return True if `player` can put a piece on `cell` next turn."""
        reserve = self.reserve[player]
        pieces = self.pieces[player]
        for size in (SMALL, MEDIUM, LARGE):
            if room[size] & cell and (reserve[size] or pieces[size] & (ALL_CELLS ^ (covered[size] | line))):
                return True
        return False

    def position_key(self, player):
        first = self.pieces[1]
        second = self.pieces[2]
        key = first[SMALL]
        for mask in (first[MEDIUM], first[LARGE], second[SMALL], second[MEDIUM], second[LARGE]):
            key = (key << 16) | mask
        return (key << 1) | (player - 1)

    def ordered_moves(self, player, first_move, ply=None):
        moves = self.moves_for(player)
        moves.sort(key=self.history.__getitem__, reverse=True)
        if ply is not None:
            for killer in reversed(self.killers[ply]):
                if killer != NO_MOVE and killer in moves:
                    moves.remove(killer)
                    moves.insert(0, killer)
        if first_move != NO_MOVE and first_move in moves:
            moves.remove(first_move)
            moves.insert(0, first_move)
        return moves

    def value_after(self, player, move, depth, alpha, beta, ply):
        winner = self.winner_after(player, move)
        if winner:
            return WIN_SCORE - ply if winner == player else -WIN_SCORE + ply
        if ply + 1 >= MAX_PLIES:
            return 0                        # nobody won inside the ply cap, so the game is a draw
        if self.extensions < MAX_EXTENSIONS and self.creates_threat(player, move):
            self.extensions += 1
            try:
                return -self.search(3 - player, depth, -beta, -alpha, ply + 1)
            finally:
                self.extensions -= 1
        if depth <= 1:
            key = self.position_key(player)
            score = self.eval_cache.get(key)
            if score is None:
                if len(self.eval_cache) >= TABLE_LIMIT:
                    self.eval_cache.clear()
                score = self.evaluate(player)
                self.eval_cache[key] = score
            return score
        return -self.search(3 - player, depth - 1, -beta, -alpha, ply + 1)

    def creates_threat(self, player, move):
        first, second = self.top_masks()
        mine = first if player == 1 else second
        masks = None
        for line in self.lines_through[(move >> 5) & 15]:
            ours = mine & line
            if ours.bit_count() == 3:
                if masks is None:
                    masks = self.landing_mask()
                if self.can_take(player, line & ~ours, line, masks[0], masks[1]):
                    return True
        return False

    def search(self, player, depth, alpha, beta, ply):
        self.nodes += 1
        if not self.nodes % CLOCK_EVERY and time.perf_counter() > self.deadline:
            raise TimeUp

        window_floor = alpha
        key = self.position_key(player)
        best_move = NO_MOVE
        entry = self.table.get(key)
        if entry is not None:
            stored_depth, stored_score, stored_flag, best_move = entry
            stored_score = self.from_table(stored_score, ply)
            if stored_depth >= depth and (stored_flag == EXACT
                                          or (stored_flag == LOWER_BOUND and stored_score >= beta)
                                          or (stored_flag == UPPER_BOUND and stored_score <= alpha)):
                return stored_score

        moves = self.ordered_moves(player, best_move, ply)
        if not moves:
            if ALLOW_MOVES:
                return -WIN_SCORE + ply # a player with no legal move loses (rule 30)
            if not self.moves_for(3 - player):
                return 0
            if ply + 1 >= MAX_PLIES:
                return 0
            if depth <= 1:
                return self.evaluate(player)
            return -self.search(3 - player, depth - 1, -beta, -alpha, ply + 1)
        best = -WIN_SCORE - 1
        for move in moves:
            self.play(player, move)
            score = self.value_after(player, move, depth, alpha, beta, ply)
            self.take_back(player, move)
            if score > best:
                best = score
                best_move = move
                if best > alpha:
                    alpha = best
                    if alpha >= beta:
                        self.history[move] += depth * depth
                        killers = self.killers[ply]
                        if killers[0] != move:
                            killers[1] = killers[0]
                            killers[0] = move
                        break
        self.store(key, depth, self.to_table(best, ply), self.to_table(window_floor, ply),self.to_table(beta, ply), best_move)
        return best

    @staticmethod
    def to_table(score, ply):
        """Turn a score found at `ply` into one that holds wherever the position is reached."""
        if score > WIN_BOUND:
            return score + ply
        if score < -WIN_BOUND:
            return score - ply
        return score

    @staticmethod
    def from_table(score, ply):
        if score > WIN_BOUND:
            return score - ply
        if score < -WIN_BOUND:
            return score + ply
        return score

    def store(self, key, depth, score, alpha, beta, move):
        if len(self.table) >= TABLE_LIMIT:
            self.table.clear()
        if score <= alpha:
            flag = UPPER_BOUND
        elif score >= beta:
            flag = LOWER_BOUND
        else:
            flag = EXACT
        self.table[key] = (depth, score, flag, move)

    def search_root(self, player, depth, ply):
        alpha = -WIN_SCORE - 1
        for move in self.ordered_moves(player, self.best_move):
            self.play(player, move)
            score = self.value_after(player, move, depth, alpha, WIN_SCORE + 1, ply)
            self.take_back(player, move)
            if score > alpha:
                alpha = score
                self.best_move = move
        self.root_score = alpha

    def step(self, board, reserves, player, opponent):
        self.deadline = time.perf_counter() + TIME_BUDGET
        ply = 2 * self.calls + player - 1
        self.calls += 1
        self.load(board, reserves)

        if len(self.table) > TABLE_LIMIT // 2 or ply >= MAX_PLIES - 12:
            self.table.clear()
        if len(self.eval_cache) > TABLE_LIMIT // 2:
            self.eval_cache.clear()
        self.killers = [[NO_MOVE, NO_MOVE] for _ in range(MAX_PLIES + 32)]
        self.history = [count >> 1 for count in self.history]

        moves = self.moves_for(player)
        if not moves:
            return random_move(board, reserves, player)
        self.best_move = moves[0]
        self.depth_reached = 0
        for depth in range(1, MAX_DEPTH + 1):
            try:
                self.search_root(player, depth, ply)
            except TimeUp:
                break
            self.depth_reached = depth
            if abs(self.root_score) >= WIN_SCORE - MAX_PLIES:
                break
        return unpack(self.best_move)
