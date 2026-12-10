"""Shared planner interface, using Claude's full response schema as the source of truth."""

from __future__ import annotations

from typing import Protocol

from claude_brain import BrainResult, Decision, Usage


class PlannerBrain(Protocol):
    model: str
    provider: str
    currency: str
    usage: Usage

    def decide(self, jpeg: bytes, objective: str, guide_excerpt: str, telemetry: str,
               history: list[str]) -> BrainResult: ...
