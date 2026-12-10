"""Shared hazard categories used by the planner and offline Footage Lab."""

from typing import Literal

HAZARD_KINDS = ("vehicle", "pedestrian", "animal", "hostile_npc", "other")
HazardKind = Literal["vehicle", "pedestrian", "animal", "hostile_npc", "other"]
