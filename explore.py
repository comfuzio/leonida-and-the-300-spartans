"""Inside buildings, under water and among animals: the parts that need no AI call.

The AI reads the screen (``Scene`` in claude_brain.py) and chooses; here is what has to be quick or exact:
watching the air during a dive, keeping an animal in the middle of the view, and moving over a keypad.
Plain Python, so it can be tested without a game.
"""

from __future__ import annotations

import re
from collections import deque

import cv2
import numpy as np

from foot import TrackResult

KEYPAD = ("123", "456", "789", " 0 ")  # a phone's; the usual one in games
MAX_CODE = 12
MAX_CLUES = 8  # that the AI gets back

RULES = """\
Buildings, clues, water and animals. Fill in `scene` only when one of these is on screen, else null. The guide, \
notes and places tell where things are; the screen is right when they disagree.
- Inside: the GPS route does not know floors or rooms, so do not use follow_gps or sprint. Turn with look, walk with \
stick_x/stick_y in short steps, or approach a door, stairs, lift, note or desk that you can see. Many doors open when \
you walk into them; others show a prompt (interact, hold it if the prompt asks for that). For another floor find stairs or \
a lift and choose the floor in its menu. If the target seems to be right here but is not in view, it is probably on \
another floor. Write the floor, the rooms you searched and the way out in progress_note.
- Clues: walk up to notes, screens, writing on walls and things on desks that may matter, read them, and copy the \
useful part (codes digit by digit) into scene.clue. You get the clues back in the telemetry, also for the next targets: \
do not copy one again that is listed there. clues_from_earlier_sessions may come from another playthrough, where codes can \
differ: read them again in the game if you can. Close a note with the prompt it shows.
- Locks and safes: only when the objective needs it opened. Use enter_code with the digits in scene.code and the key that is \
highlighted now in scene.key; it moves over a number pad (1 2 3 on top, 0 at the bottom) and presses each digit. Check \
the display, then confirm with interact. If telemetry says code_interrupted, clear the digits that are still on the display first. A code read in this session is better than one from a guide, because some differ \
between games. Never guess codes. If the lock works in another way (dial, drill, hacking), follow its prompts with interact, or \
walk with stick_x to push the left stick.
- swim: in the water, pushes stick_x/stick_y (0, 1 = ahead) while `button` is held down, for hold_seconds. Set \
scene.underwater and scene.air every time you are below the surface. Leonida watches the air and swims up by itself when it \
runs low; do not dive again before the meter is full. Prefer going up early to a last look around.
- defend: only against an animal that is attacking you (shark, alligator), with a weapon already in the hands (under water the \
speargun). Give its position as target_x, target_y and list animal in hazards_seen. It aims and fires for hold_seconds \
(1-4). If it is not coming for you, swim or walk away instead. Never use it on people.
- study: an animal in view that is not studied yet: give its position as target_x, target_y and its name in scene.animal. \
It holds the focus trigger, keeps the animal in the middle and holds the study button. Put weapons away first, or it would \
aim at the animal, and keep your distance so that it does not run. The telemetry lists animals already studied: leave those \
alone. When the game shows that an animal is studied, or lists studied animals in a menu, put the names in scene.studied.\
"""


def read_air(frame: np.ndarray, bar: tuple[float, float, float, float] | None) -> float | None:
    """The oxygen meter of GTA VI: the bright part of the bar in ``bar`` (fractions of the picture), from 0
    to 1. None: not on screen, or it is the stamina bar, which has a lightning icon in the same place."""
    if bar is None:
        return None
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = bar
    row = frame[int(y0 * h):max(int(y0 * h) + 1, int(y1 * h)), int(x0 * w):int(x1 * w)]
    icon = frame[int((y0 - 0.007) * h):int((y1 + 0.007) * h), int((x0 - 0.0137) * w):int((x0 - 0.0029) * w)]
    if not row.size or not icon.size:
        return None
    hsv = cv2.cvtColor(row, cv2.COLOR_BGR2HSV)
    teal = (hsv[..., 0] > 78) & (hsv[..., 0] < 112) & (hsv[..., 1] > 80)
    full = (teal & (hsv[..., 2] > 170)).mean(axis=0) > 0.6
    bar_shown = (teal & (hsv[..., 2] > 70)).mean(axis=0) > 0.6
    n = int(full.sum())
    if bar_shown.mean() < 0.95 or full[n + 1 + full.size // 30:].any():
        return None  # no bar, or the bright part is not one piece from the left
    # Lungs: two lobes with a dark gap between them at the bottom.
    low = cv2.resize(icon.max(axis=2), (24, 24), interpolation=cv2.INTER_AREA)[13:18].mean(axis=0)
    left, gap, right = low[4:10].max(), low[10:14].min(), low[14:20].max()
    return n / full.size if min(left, right) > 1.35 * gap else None


class AirWatch:
    """How much air is left, between two looks of the AI. Where the meter cannot be read from the picture
    (``see_bar``), it assumes a short breath, so that it is wrong on the safe side."""

    BREATH_S = 40.0  # assumed until two readings show how fast the meter really drops
    LOW = 0.35

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._air: float | None = None  # None: not under water
        self._t = 0.0
        self._read = False  # ``_air`` comes from the meter
        self._rate = 1.0 / self.BREATH_S
        self._bar: float | None = None
        self._bar_t = float("-inf")
        self._rises = 0  # readings in a row above ``_bar``
        self._sure = True  # False: somebody else had the controller since, see ``doubt``

    @property
    def underwater(self) -> bool:
        return self._air is not None

    @property
    def measured(self) -> bool:
        """The meter was read during this dive; else the air is only a guess."""
        return self._read

    @property
    def sure(self) -> bool:
        return self._sure

    def doubt(self) -> None:
        """Leonida did not play for a moment (pause, co-pilot, no controller, no picture): the character may be out
        of the water by now. Nothing runs low until the meter or the AI says that it is still below; the time in
        between counts then."""
        self._sure = self._air is None

    def dive(self, now: float) -> None:
        """The dive button was pressed: count from here, whatever the next picture shows."""
        self._sure = True
        if self._air is None:
            self._air, self._t = 1.0, now

    def report(self, underwater: bool, air: float, seen_at: float) -> None:
        """What the AI read in the picture taken at ``seen_at``; ``air`` below 0 = no meter visible."""
        if not underwater:
            self.reset()
            return
        self.dive(seen_at)
        if air < 0:
            return
        dt = seen_at - self._t
        if self._read and dt > 1.0:
            # Never "it does not drop at all": a misread meter must not switch the watch off.
            self._rate = min(0.1, max(1 / 300, (self._air - air) / dt))
        self._air, self._t, self._read = min(1.0, air), seen_at, True

    def see_bar(self, air: float | None, now: float) -> None:
        """The meter read from the picture (``read_air``). It only fills up at the surface."""
        if air is None:
            return
        before, self._bar_t = self._bar, now
        if before is not None and air > before + 0.02:
            self._rises += 1
            if self._rises >= 2:  # one alone may be misread, and would end the way up
                self.reset()
                self._bar, self._bar_t = air, now
            return
        self._bar, self._rises = air, 0
        if self.underwater or (before is not None and air < before):
            self.report(True, air, now)

    def sees_bar(self, now: float) -> bool:
        """The meter itself was read just now: better than what the AI saw in an older picture."""
        return now - self._bar_t < 3.0

    def left(self, now: float) -> float | None:
        return None if self._air is None or not self._sure else max(0.0, self._air - self._rate * max(0.0, now - self._t))

    def low(self, now: float) -> bool:
        left = self.left(now)
        return left is not None and left <= self.LOW


class Aim:
    """Turns the camera until the tracked animal is in the middle and says when it is steady there."""

    def __init__(self, gain: float = 1.6, close: float = 0.07, steady: int = 3) -> None:
        self.gain, self.close, self.steady = gain, close, steady
        self._on = 0

    def reset(self) -> None:
        self._on = 0

    def update(self, track: TrackResult) -> tuple[float, float, bool]:
        """(turn right, turn up, on target), turns from -1 to 1."""
        if not track.found:
            self._on = 0
            return 0.0, 0.0, False
        dx, dy = track.x - 0.5, 0.5 - track.y
        near = abs(dx) <= self.close and abs(dy) <= self.close
        self._on = self._on + 1 if near else 0
        turn = [0.0 if abs(v) <= self.close / 2 else max(-0.6, min(0.6, self.gain * v)) for v in (dx, dy)]
        return turn[0], turn[1], self._on >= self.steady


def pick_clues(clues: list[str], limit: int = MAX_CLUES) -> list[str]:
    """The clues worth telling the AI, in their order (oldest first). Only when there are too many, some are left
    out: first what a newer one says in other words, then those without a number, then the oldest."""
    def parts(text: str) -> tuple[list[str], set[str]]:
        return re.findall(r"\d+", text), set(re.findall(r"[^\W\d]+", text.lower()))

    def says_the_same(a: str, b: str) -> bool:
        (na, wa), (nb, wb) = parts(a), parts(b)
        return na == nb and len(wa & wb) >= 0.6 * min(len(wa), len(wb))

    clues = list(dict.fromkeys(clues))
    while len(clues) > limit:
        drop = next((i for i, c in enumerate(clues) if any(says_the_same(c, n) for n in clues[i + 1:])), None)
        if drop is None:
            drop = next((i for i, c in enumerate(clues) if not re.search(r"\d", c)), 0)
        del clues[drop]
    return clues


def clean_code(code: str) -> str:
    """The digits of a code the AI read ("44-01 7" -> "44017"), or "" when it is not a plain number."""
    code = re.sub(r"[\s\-.,]", "", code)
    return code if re.fullmatch(rf"[0-9]{{1,{MAX_CODE}}}", code) else ""


def code_steps(code: str, start: str, layout: tuple[str, ...] = KEYPAD) -> list[str] | None:
    """The buttons that type ``code`` on a number pad whose key ``start`` is highlighted. None when that key or
    a digit is not on the pad."""
    where = {k: (r, c) for r, row in enumerate(layout) for c, k in enumerate(row) if k != " "}
    if start not in where or not code or any(k not in where for k in code):
        return None
    moves = {"DPAD_UP": (-1, 0), "DPAD_DOWN": (1, 0), "DPAD_LEFT": (0, -1), "DPAD_RIGHT": (0, 1)}
    keys, at, out = set(where.values()), where[start], []
    for digit in code:
        goal, seen, todo = where[digit], {at}, deque([(at, [])])
        while todo:  # shortest way over existing keys: a gap in the pad cannot be crossed
            pos, way = todo.popleft()
            if pos == goal:
                out += [*way, "A"]
                break
            for name, (dr, dc) in moves.items():
                nxt = (pos[0] + dr, pos[1] + dc)
                if nxt in keys and nxt not in seen:
                    seen.add(nxt)
                    todo.append((nxt, [*way, name]))
        else:
            return None
        at = goal
    return out
