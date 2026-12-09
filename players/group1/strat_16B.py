"""Extend Strat8B with food search and more precise waypoint navigation.

Before finding food, bytes 8–12 store the 36-bit search mask. After finding
food, bytes 8–11 store the position and bytes 12–13 store the feeding waypoint.
"""

from __future__ import annotations

from struct import Struct

from core.action import Action
from core.constants import DAYS_PER_SEASON, OCEAN_SIZE
from core.snapshot import JellyfishSnapshot
from players.group1.common import ACTIONS, CELL_8_KM, VELOCITIES_127, route_lp
from players.group1.strat_8B import _FLAG, _HEADING_MASK, Strat8B, _is_one_way

_POSE = Struct("<2H")
_POSE_SCALE = (1 << 16) / OCEAN_SIZE
_POSITION_MASK = (1 << 16) - 1
_SURVEY_CELL_KM = OCEAN_SIZE / 32
_ALL_SURVEY_CELLS = (1 << 36) - 1
_SEARCH_MASK = slice(8, 13)
_SEARCH_START_DAY = DAYS_PER_SEASON + 1 - 55
_SEARCH_END_DAY = 2 * DAYS_PER_SEASON - 25


def _wrap_delta(delta: float) -> float:
    half_ocean = OCEAN_SIZE / 2
    return (delta + half_ocean) % OCEAN_SIZE - half_ocean


def _coverage_masks(radius: float) -> tuple[int, ...]:
    masks = []
    spacing = OCEAN_SIZE / 6
    for fine_y in range(32):
        for fine_x in range(32):
            mask = 0
            for cell_y in range(6):
                for cell_x in range(6):
                    dx = _wrap_delta(cell_x * spacing - fine_x * _SURVEY_CELL_KM)
                    dy = _wrap_delta(cell_y * spacing - fine_y * _SURVEY_CELL_KM)
                    if dx**2 + dy**2 <= radius**2:
                        mask |= 1 << (cell_y * 6 + cell_x)
            masks.append(mask)
    return tuple(masks)


_ABSENT_FOOD = _coverage_masks(110)
_REACHABLE_FOOD = _coverage_masks(175)


def _survey_index(x: float, y: float) -> int:
    return (round(y / _SURVEY_CELL_KM) & 31) * 32 + (round(x / _SURVEY_CELL_KM) & 31)


def _learned_currents(memory: bytearray) -> tuple[tuple[float, float], ...] | None:
    h0, h1, h2, h3 = (value & _HEADING_MASK for value in memory[:4])
    headings = (h0, h1, h2, h3)
    if not all(headings) or _is_one_way(h0, h1, h2, h3):
        return None
    return tuple(
        VELOCITIES_127[layer][heading] for layer, heading in enumerate(headings)
    )


class Strat16B(Strat8B):
    def act(self, snapshot: JellyfishSnapshot) -> Action:
        memory = snapshot.memory
        old_x, old_y = memory[4], memory[5]
        was_in_predator = bool(memory[0] & _FLAG)
        had_food = bool(memory[1] & _FLAG)
        base_action = super().act(snapshot)

        if not memory[1] & _FLAG:
            return self._search_before_food(snapshot, base_action, was_in_predator)

        if not had_food:
            _POSE.pack_into(memory, 8, old_x << 8, old_y << 8)
        return self._navigate_after_food(
            snapshot, base_action, was_in_predator, had_food
        )

    def _search_before_food(
        self, snapshot: JellyfishSnapshot, action: Action, was_in_predator: bool
    ) -> Action:
        memory = snapshot.memory
        if snapshot.in_predator_zone or was_in_predator:
            return action

        x, y = memory[4] * CELL_8_KM, memory[5] * CELL_8_KM
        absent = _ABSENT_FOOD[_survey_index(x, y)]
        excluded = int.from_bytes(memory[_SEARCH_MASK], "little") | absent
        if excluded == _ALL_SURVEY_CELLS:
            excluded = absent
        memory[_SEARCH_MASK] = excluded.to_bytes(5, "little")

        if not _SEARCH_START_DAY <= snapshot.day_of_year <= _SEARCH_END_DAY:
            return action
        currents = _learned_currents(memory)
        if currents is None:
            return action

        gains = []
        for vx, vy in currents:
            sweep = 0
            for days in (3, 6, 9, 12):
                sweep |= _REACHABLE_FOOD[_survey_index(x + days * vx, y + days * vy)]
            gains.append((sweep & ~excluded).bit_count())
        best_depth = max(range(len(gains)), key=gains.__getitem__)
        if gains[best_depth] >= gains[action.depth] + 2:
            return ACTIONS[best_depth]
        return action

    def _navigate_after_food(
        self,
        snapshot: JellyfishSnapshot,
        action: Action,
        was_in_predator: bool,
        had_food: bool,
    ) -> Action:
        memory = snapshot.memory
        position_x, position_y = _POSE.unpack_from(memory, 8)
        vx, vy = snapshot.velocity
        age = snapshot.age_days
        if age > 1 or (age == 1 and snapshot.birth_day_of_year == 1):
            position_x = (position_x + round(vx * _POSE_SCALE)) & _POSITION_MASK
            position_y = (position_y + round(vy * _POSE_SCALE)) & _POSITION_MASK
            _POSE.pack_into(memory, 8, position_x, position_y)
        x, y = position_x / _POSE_SCALE, position_y / _POSE_SCALE

        if not had_food:
            memory[12] = round((x + vx * 30 / snapshot.speed) / CELL_8_KM) & 255
            memory[13] = round((y + vy * 30 / snapshot.speed) / CELL_8_KM) & 255
        if snapshot.in_predator_zone or was_in_predator:
            return action
        currents = _learned_currents(memory)
        if currents is None:
            return action

        breeding = snapshot.reproduction_capacity > 0 and snapshot.day_of_year >= 215
        target_x, target_y = (
            (0, 0) if breeding else (memory[12] * CELL_8_KM, memory[13] * CELL_8_KM)
        )
        inside = snapshot.in_breeding_zone if breeding else snapshot.in_feeding_zone
        return ACTIONS[
            route_lp(
                currents, _wrap_delta(target_x - x), _wrap_delta(target_y - y), inside
            )
        ]
