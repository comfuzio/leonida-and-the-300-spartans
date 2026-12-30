"""Books a RydeMe cab to the destination, gets in and rides along (GTA VI). No AI.

Where things are on these screens was measured in pictures from public guides; one ride on a PS5 (with an AI at the
controller) showed the order of the steps. So nothing here counts on a button having worked: every press is checked in
the next pictures, and when they do not show what they should, the phone is put away and ``why`` says what was missing.
Cross is only pressed on the app that is called RydeMe and on "Book Ryde", so nothing else is ever bought, and only when
the price could be read in both places where the phone shows it and is within the player's limit. Triangle, which
would also steal a car, is only pressed when the game itself says that it is for the ride, or right beside the cab's icon
with one single car in reach. Square is never pressed, and L2, which offers paid extras during the ride, neither.
"""

from __future__ import annotations

import math
from collections.abc import Generator
from functools import cached_property, lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import menutext
import minimap_icons
from capture import PHONE, middle_16_9
from capture import part as _cut
from mapindex import LABEL_STEP, LABEL_Y
from menutext import fits
from signs import Pads
from traffic import RIDER, Box

# ---- where things are, as fractions of the picture ----
APP = (0.615, 0.80, 0.685, 0.885)  # the name of the chosen app, below the phone
NOTICE = (0.812, 0.932, 0.985, 0.968)  # the second line of a message
HELP = (0.083, 0.27, 0.205, 0.31)  # "Press (Triangle) to get in your ride.", after the sign
PINK = (150, 60, 70), (179, 255, 255)  # RydeMe's colour, with which the chosen button is outlined
# ---- texts ----
BUTTONS = ("Book Ryde", "Choose Ryde", "Change Destination", "Cancel Ryde")
OTHER_APPS = ("BuckMe", "WhatUp", "Scooter Bros")  # the first is the most alike
LABELS = {"SELECT": 44, "BACK": 33, "EXIT": 25, "DRIVER": 44, "CLOSE": 36}  # and how wide they are at 1211 pixels
NOTICES = {"Your driver is on the way": "coming", "Your driver has arrived": "here", "Trip canceled": "canceled",
           "No drivers nearby": "none"}
GET_IN = "to get in your ride"
LIKE, CLEARER = 0.72, 0.1  # likeness with the expected text; and so much more than with any other
# The price on "Trip Details", in widths of the button "Book Ryde" from its middle: inside the button, and pink above it.
IN_BUTTON, ABOVE = (-0.17, -0.055, 0.12, 0.055), (-0.44, -0.64, -0.18, -0.515)
DIGIT = 0.0384  # height of its digits in the same measure
PRICES, PRICE_S = 5, 6.0  # so many pictures are read, in at most so long
PRICE, NOT_SURE = 0.74, 0.04  # mean likeness (real ones: 0.81 to 0.87); readings nearly as likely as the best one may also be right
LABEL, BUTTON = 0.61, 0.70  # the same for words that are compared as a whole. Real ones: 0.63 to 0.84, 0.75 to 0.84
# ---- limits, in seconds ----
BOOK_S, COME_S, REACH_S, RIDE_S = 2 * 60.0, 3 * 60.0, 2 * 60.0, 15 * 60.0
MAX_S = BOOK_S + COME_S + REACH_S + RIDE_S + 30.0
OPEN_S, STEP_S, SCREEN_S = 4.0, 0.45, 6.0  # for the phone to come out, a press to show, an app to open
SIT_S = 12.0  # to walk round the cab and get in
GONE_S = 5.0  # so long without the cab's icon, or without "DRIVER", before it counts
LOOK_S = 0.2  # looking for the cab's icon takes a moment, so not in every picture
TAP_S = 0.1
# ---- on the way to the cab, in pixels at 1080p ----
BESIDE = 45.0  # right beside it: 30 were measured at its door
NEARER, NEARER_S = 5.0, 10.0  # it has to get nearer by this in this time
APPS = 4  # the phone has this many in a row


@lru_cache(maxsize=None)
def _text(text: str) -> tuple[np.ndarray, int]:
    """The text as a large picture with some room around it, and its width without that."""
    page = Image.new("L", (1000, 110), 0)
    ImageDraw.Draw(page).text((20, 20), text, fill=255, font=ImageFont.load_default(60), stroke_width=1)
    a = np.array(page)
    x, y, w, h = cv2.boundingRect((a > 40).astype(np.uint8))
    return a[y - 9:y + h + 9, x - 9:x + w + 9], w


def _sized(text: str, scale: float) -> np.ndarray:
    return cv2.resize(_text(text)[0], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)


@lru_cache(maxsize=200)
def _capitals(word: str, wide: int, high: int) -> np.ndarray:
    """A word in the narrow capitals beside the buttons."""
    page, x = np.zeros((200, 900), np.uint8), 40
    for c in word:
        cv2.putText(page, c, (x, 140), 255, cv2.FontFace("sans"), 80, 700)
        x = int(np.flatnonzero(page.any(0)).max()) + 9
    x, y, w, h = cv2.boundingRect(page)
    small = cv2.resize(page[y:y + h, x:x + w], (wide, high), interpolation=cv2.INTER_AREA)
    return cv2.copyMakeBorder(small, 2, 2, 2, 2, cv2.BORDER_CONSTANT).astype(np.float32)


def _like(picture: np.ndarray, word: np.ndarray) -> float:
    """0..1: how much the most similar place in the picture looks like this word."""
    if picture.shape[0] < word.shape[0] or picture.shape[1] < word.shape[1]:
        return 0.0
    like = float(cv2.matchTemplate(picture, word, cv2.TM_CCOEFF_NORMED).max())
    return like if math.isfinite(like) else 0.0


class View:
    """What one picture shows. Everything is read only when somebody asks for it."""

    def __init__(self, frame: np.ndarray, reading=None) -> None:
        self.frame, self.reading = frame, reading  # reading: a GpsReading while the minimap is certainly there
        self.f = middle_16_9(frame)
        self._labels: dict[int, dict[str, float]] = {}
        self._outline: tuple[float, float, float, float] | None = None  # the chosen button: its middle, width and tilt

    def _label(self, i: int, word: str) -> bool:
        """Is this the word beside the i-th of the five buttons at the bottom right?"""
        if i not in self._labels:
            y, k = LABEL_Y + i * LABEL_STEP, self.f.shape[1] / 1211  # they were measured in pictures of this width
            area = _cut(self.f, 0.90, y - 0.02, 0.9645, y + 0.02).min(2).astype(np.float32)
            self._labels[i] = {w: max(_like(area, _capitals(w, round(wide * k * size), round(12.5 * k))) for size in (0.95, 1.0, 1.05))
                               for w, wide in LABELS.items()}
        like = self._labels[i]
        return like[word] >= LABEL and all(like[word] >= v + CLEARER for w, v in like.items() if w != word)

    @cached_property
    def phone(self) -> str:
        """"home": the apps; "app": one of them is open; "": no phone."""
        return "app" if self._label(4, "BACK") else "home" if self._label(4, "EXIT") and self._label(3, "SELECT") else ""

    @cached_property
    def on_rydeme(self) -> bool:
        """The chosen app is called RydeMe. Its name stands a little askew below the phone."""
        pic = cv2.cvtColor(_cut(self.f, *APP), cv2.COLOR_BGR2GRAY)
        h, w = pic.shape
        turn = cv2.getRotationMatrix2D((w / 2, h / 2), 3.5, 1)
        pic = cv2.warpAffine(pic, turn, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        scale = self.f.shape[1] / 1211 * 36.5 / _text("RydeMe")[1]
        like = {name: max(_like(pic, _sized(name, scale * k)) for k in (0.9, 0.95, 1.0, 1.05, 1.1)) for name in ("RydeMe", *OTHER_APPS)}
        mine = like.pop("RydeMe")
        return mine >= 0.7 and mine >= max(like.values()) + 0.04

    @cached_property
    def button(self) -> str:
        """The button of RydeMe that Cross would press now, "list" for one of the cards on its first screen, or ""
        when it is not clear."""
        h, w = self.f.shape[:2]
        mask = cv2.dilate(cv2.inRange(cv2.cvtColor(self.f, cv2.COLOR_BGR2HSV), *PINK), np.ones((3, 3), np.uint8))
        gray = cv2.cvtColor(self.f, cv2.COLOR_BGR2GRAY)
        like, cards = dict.fromkeys(BUTTONS, 0.0), 0
        for c in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if len(c) < 4 or cv2.boundingRect(c)[2] < 0.1 * w:
                continue
            (cx, cy), (bw, bh), tilt = cv2.minAreaRect(c)
            if bw < bh:
                bw, bh, tilt = bh, bw, tilt - 90
            tilt = (tilt + 90) % 180 - 90
            if abs(tilt) > 14 or not (0.12 * w < bw < 0.3 * w and 2.2 < bw / max(bh, 1.0) < 11):
                continue
            m = cv2.getRotationMatrix2D((cx, cy), tilt, 1)
            m[:, 2] += bw / 2 + 3 - cx, bh / 2 + 3 - cy
            size = round(bw) + 6, round(bh) + 6
            inner = cv2.warpAffine(mask, m, size)[round(bh * 0.25) + 3:round(bh * 0.75) + 3, round(bw * 0.1):round(bw * 0.9)]
            if inner.size == 0 or (inner > 0).mean() > 0.3:  # the title is all pink
                continue
            if bw < 4 * bh:
                cards += 1
                continue
            self._outline = cx, cy, bw, tilt
            flat = cv2.warpAffine(gray, m, size, flags=cv2.INTER_CUBIC).astype(np.float32)
            scale = 0.27 * bw / _text("Book Ryde")[1]
            for b in BUTTONS:
                like[b] = max(like[b], *(_like(flat, _sized(b, scale * k)) for k in (0.88, 0.92, 0.96, 1.0, 1.04, 1.08)))
        (first, name), (second, _) = sorted(((v, b) for b, v in like.items()), reverse=True)[:2]
        if first >= BUTTON and first - second >= (0.12 if name == "Book Ryde" else 0.05):
            return name if not cards else ""
        return "list" if cards else ""

    @cached_property
    def price(self) -> dict[int, float]:
        """What the ride may cost in dollars -> the mean likeness of the two places that say so. Empty when "Book Ryde" is
        not chosen, or when one of them cannot be read."""
        if self.button != "Book Ryde" or self._outline is None:
            return {}
        cx, cy, wide, tilt = self._outline
        pic, (h, w) = getattr(self.frame, "phone", None), self.f.shape[:2]
        if pic is None:
            pic = self.f
        else:  # as sharp as it came
            k = pic.shape[1] / ((PHONE[2] - PHONE[0]) * w)
            cx, cy, wide = (cx - PHONE[0] * w) * k, (cy - PHONE[1] * h) * k, wide * k
        k = 800 / wide

        def flat(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
            m = cv2.getRotationMatrix2D((cx, cy), tilt, k)
            m[:, 2] += -x0 * 800 - cx, -y0 * 800 - cy
            return cv2.warpAffine(pic, m, (round((x1 - x0) * 800), round((y1 - y0) * 800)), flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REPLICATE)
        one = menutext.dollars(flat(*IN_BUTTON).min(2), 800 * DIGIT, True)
        two = menutext.dollars(flat(*ABOVE).max(2), 800 * DIGIT, False) if one else {}
        both = {v: (one[v] + two[v]) / 2 for v in one.keys() & two.keys()}
        return both if max(both.values(), default=0.0) >= PRICE else {}

    def _read(self, *where: float) -> list[str]:
        """The line there, as it is and with only what is really bright, as the street may be behind it."""
        part = _cut(self.f, *where)
        if not part.size:
            return []
        bright = np.clip((part.min(2).astype(np.float32) - 150) * 3, 0, 255).astype(np.uint8)
        lines = menutext.read(cv2.cvtColor(part, cv2.COLOR_BGR2GRAY)), menutext.read(bright)
        return [t.text for t in lines if t is not None]

    @cached_property
    def notice(self) -> str:
        """The message at the bottom right, one of ``NOTICES``."""
        like = sorted(((fits(t, n), n) for t in self._read(*NOTICE) for n in NOTICES), reverse=True)
        if not like or like[0][0] < LIKE:
            return ""
        return NOTICES[like[0][1]]

    @cached_property
    def get_in(self) -> bool:
        """The game says that Triangle is for the ride."""
        return any(fits(t, GET_IN) >= LIKE for t in self._read(*HELP))

    @cached_property
    def driver(self) -> bool:
        """"DRIVER" beside L2: the character is a passenger (or just getting in)."""
        return self._label(4, "DRIVER")

    @cached_property
    def cab(self) -> minimap_icons.Spot | None:
        return minimap_icons.cab(self.frame, self.reading) if self.reading is not None else None


def only_car(boxes: list[Box], side: float) -> bool:
    """Is one single vehicle in reach, and is it where the cab's icon is (``side``: radians, + = right)? """
    near = [b for b in boxes if (b.kind not in RIDER or b.kind in ("motorcycle", "bicycle")) and b.y1 > 0.55
            and (b.x1 - b.x0 > 0.2 or b.y1 - b.y0 > 0.25)]
    if len(near) != 1 or abs(side) > math.radians(80):  # what is beside or behind the camera is not in the picture
        return False
    return near[0].x0 < 0.5 + max(0.0, side) / 2 + 0.05 and near[0].x1 > 0.5 + min(0.0, side) / 2 - 0.05


Steps = Generator["str | Pads", None, bool]


class Cab:
    """A small state machine like the one in mapindex.py: ``update`` says what to press."""

    name = "RydeMe"

    def __init__(self, now: float, limit: int) -> None:
        """``limit``: the most dollars it may cost; 0: book none, only ride along in one that is there already."""
        self.limit = limit
        self.numbers: dict[str, float] = {}  # for the report
        self._price = 0
        self.done, self.ok, self.why = False, False, ""
        self.log: list[str] = []
        self.now = now
        self.view: View | None = None
        self._fresh = False
        self._boxes: tuple[float, list[Box]] | None = None  # the last answer of the car recognition
        self.posture = ""  # on foot or in a vehicle, by that answer
        self.posture_n = 0  # how many answers in a row said so
        self.looks = False  # it wants to know what the car recognition sees
        self._run = self._steps()

    @property
    def offer(self) -> bool:
        """The phone has a Square sign of its own, which is no struggle."""
        return self.view is not None and self.view.phone != ""

    def see(self, boxes: list[Box], posture: str) -> None:
        """A new answer of the car recognition."""
        self._boxes = self.now, boxes
        self.posture_n = self.posture_n + 1 if posture == self.posture else 1
        self.posture = posture

    def update(self, frame: np.ndarray, now: float, fresh: bool = True, reading=None) -> Pads:
        self.now = now
        if self.done:
            return Pads()
        self._fresh = fresh or self.view is None
        if self._fresh:
            self.view = View(frame, reading)
        try:
            do = next(self._run)
        except StopIteration as end:
            self.done, self.ok = True, bool(end.value)
            return Pads()
        return do if isinstance(do, Pads) else Pads(press=do, hold=TAP_S)

    # -- helpers for the steps
    def _wait(self, seconds: float, until, times: int = 2, apart: float = 0.0) -> Steps:
        """Until ``until()`` is true in two new pictures in a row; False when the time is over. ``apart``: bad pictures
        may be in between, for so many seconds."""
        end, n, last = self.now + seconds, 0, -math.inf
        while self.now < end:
            yield ""
            if self._fresh:
                if until():
                    n, last = n + 1, self.now
                elif self.now - last >= apart:
                    n = 0
                if n >= times:
                    return True
        return False

    def _button(self, seconds: float) -> Generator[str | Pads, None, str]:
        """RydeMe's chosen button: the same in two pictures, and it is there in the newest one. In a bad picture it cannot
        be read; such pictures may be in between, but none that shows another button."""
        end, last, seen = self.now + seconds, "", self.now
        while self.now < end:
            yield ""
            if self._fresh and self.view.phone == "app" and self.view.button:
                if self.view.button == last and self.now - seen < 1.5:
                    return last
                last, seen = self.view.button, self.now
        return ""

    def _no(self, why: str) -> bool:
        self.why = why
        return False

    # -- the way
    def _steps(self) -> Steps:
        if not (yield from self._wait(1.5, lambda: self.view.driver, 3)):  # else it sits in it already, after a pause
            booked = yield from self._book()
            away = yield from self._put_away()
            if not booked:
                return False
            if not away:
                return self._no("the cab is booked, but the phone was not put away")
            if not (yield from self._come()) or not (yield from self._reach()) or not (yield from self._get_in()):
                return False
        self.log.append("Cab: riding along.")
        return (yield from self._ride())

    def _book(self) -> Steps:
        end = self.now + BOOK_S
        if self.limit <= 0:
            return self._no("Leonida may not book one: see \"Most a cab may cost\"")
        if not (yield from self._open()) or not (yield from self._to_rydeme()):
            return False
        yield "A"
        button = yield from self._button(SCREEN_S)
        if not button:
            return self._no("no button was recognised in RydeMe: it takes no booking when the police are after you, in some "
                            "missions and away from a road" if self.view.phone == "app" else "RydeMe did not open")
        while self.now < end:
            if button == "Book Ryde":
                if not (yield from self._cheap()):  # when it ends, the newest picture shows the button and its price
                    return False
                yield "A"
                booked = lambda: self.view.notice == "coming" or self.view.button == "Cancel Ryde"  # noqa: E731
                if (yield from self._wait(SCREEN_S, lambda: booked() or self.view.notice == "none", apart=1.5)) and booked():
                    self.numbers["$ spent on cabs"] = self._price
                    self.log.append("Cab: booked. The fare is paid with the game's money, from BuckMe.")
                    return True
                return self._no("no driver is near by" if self.view.notice == "none" else "RydeMe did not take the booking")
            if button == "Cancel Ryde":
                self.log.append("Cab: one is booked already.")
                return True
            if button == "Choose Ryde":  # the one below
                yield "DPAD_UP"
                if (yield from self._wait(2.5, lambda: self.view.button == "Book Ryde", apart=1.5)):
                    button = "Book Ryde"
                    continue
                button = yield from self._button(1.5)
                if button in ("Book Ryde", "Choose Ryde"):  # the second: the press got lost
                    continue
            if button == "Change Destination":
                return self._no("RydeMe offers no ride to there from here: it is too close, or no road is near")
            if button == "list":
                return self._no("RydeMe does not know the destination: set it on the map first")
            break
        return self._no('the button "Book Ryde" was not recognised')

    def _cheap(self) -> Steps:
        """Read the price in several pictures. Only when all that it may be is within the limit, the cab is booked.
        When one picture says too much and another does not, it counts again from there: the price may just have changed."""
        end, n, total, last, too_much = self.now + PRICE_S, 0, {}, -math.inf, False
        while self.now < end:
            if self._fresh and self.view.button not in ("Book Ryde", ""):
                return self._no("the chosen button changed while the price was read, so nothing was booked")
            if self._fresh and self.now - last >= LOOK_S / 2 and self.view.price:
                price = self.view.price
                high = max(v for v, like in price.items() if like > max(price.values()) - NOT_SURE / 2) > self.limit
                if n and high != too_much:
                    n, total = 0, {}
                n, last, too_much = n + 1, self.now, high
                for v, like in price.items():
                    total[v] = total.get(v, 0.0) + like
                if n == PRICES:
                    break
            yield ""
        best = max(total, key=total.__getitem__, default=0)
        if n < PRICES:
            return self._no("the price was not readable, so nothing was booked")
        may_be = [v for v, like in total.items() if like > total[best] - NOT_SURE / 2 * n]
        if max(may_be) <= self.limit and not too_much:
            self._price = best
            self.log.append(f"Cab: it costs ${best}, and up to ${self.limit} is allowed.")
            return True
        if best > self.limit:
            return self._no(f"it would cost ${best}, more than the ${self.limit} that a cab may cost")
        return self._no(f"it seems to cost ${best}, but it could also be ${max(may_be)}, more than the ${self.limit} that a cab may cost")

    def _open(self) -> Steps:
        for _ in range(2):  # a press can get lost
            if self.view.phone:  # still out, after an interruption
                break
            yield "DPAD_UP"
            if (yield from self._wait(OPEN_S, lambda: self.view.phone != "")):
                break
        else:
            return self._no("the phone was not recognised")
        for _ in range(3):  # an app may still be open
            if self.view.phone == "home":
                return True
            yield "B"
            yield from self._wait(1.5, lambda: self.view.phone == "home")
        return self.view.phone == "home" or self._no("the phone's apps were not recognised")

    def _to_rydeme(self) -> Steps:
        """To the top left, then through all rows. Its place depends on how many apps there are."""
        row = ["DPAD_RIGHT"] * (APPS - 1) + ["DPAD_DOWN"] + ["DPAD_LEFT"] * (APPS - 1) + ["DPAD_DOWN"]
        for way in (["DPAD_UP"] * APPS + ["DPAD_LEFT"] * (APPS - 1) + row * 2) * 2:
            if (yield from self._wait(STEP_S, lambda: self.view.on_rydeme)):
                return True
            if self.view.phone != "home" and not (yield from self._wait(1.5, lambda: self.view.phone == "home")):
                return self._no("the phone was put away")
            yield way
        return self._no("the app RydeMe was not found on the phone: the story has to bring it first")

    def _put_away(self) -> Steps:
        """Circle, but only while the phone is seen: on foot it does something else."""
        end, n, clear = self.now + 20.0, 0, self.now
        while self.now < end:
            if self.view.phone != "" and n < 5:
                n += 1
                yield "B"
                yield from self._wait(0.6, lambda: False)
                clear = self.now
                continue
            if self.view.phone or self.view.notice or self.view.button:  # a message hides the signs of the phone
                clear = self.now
            elif self.now - clear > 0.8:
                return True
            yield ""
        return False

    def _come(self) -> Steps:
        """Wait where it was booked: the driver leaves when the character goes away."""
        end, still, at, last = self.now + COME_S, self.now, None, self.now
        while self.now < end:
            yield ""
            if not self._fresh or self.now - last < LOOK_S:
                continue
            last = self.now
            if self.view.notice in ("canceled", "none"):
                return self._no("the ride was cancelled")
            if self.view.notice == "here" or self.view.get_in:
                return True
            cab = self.view.cab  # the message may have been missed: it is there and stands
            if cab is None or at is None or math.hypot(cab.dx - at.dx, cab.dy - at.dy) > 3:
                still, at = self.now, cab
            elif self.now - still > (4.0 if cab.inside else 12.0):  # on the edge it may still be coming straight here
                return True
        return self._no(f"no cab came within {COME_S / 60:.0f} minutes")

    def _reach(self) -> Steps:
        """Walk towards its icon on the minimap, until the game offers the ride or it is right beside."""
        end, self.looks = self.now + REACH_S, True
        seen, best, best_t, clear, prompt = self.now, math.inf, self.now, 0, 0
        spot, beside, last, turn = None, None, self.now, 0.0
        while self.now < end:
            yield self._towards(spot) if spot is not None else Pads(rx=turn)
            turn = turn if self.now - last < 0.5 else 0.0
            if not self._fresh or self.now - last < LOOK_S / 2:
                continue
            last = self.now
            if self.view.notice == "canceled":
                return self._no("the driver did not wait")
            prompt = prompt + 1 if self.view.get_in else 0
            if prompt >= 2:
                return True
            now_at = self.view.cab
            if now_at is None:
                if self.now - seen > GONE_S:
                    return self._no("the cab's icon is gone from the minimap")
                if self.now - seen > 0.6:
                    spot = None
                continue
            seen = self.now
            if now_at.far > BESIDE:
                spot, beside, clear = now_at, None, 0
                if now_at.far < best - NEARER or not now_at.inside and self.now - best_t < 4 * NEARER_S and best == math.inf:
                    best, best_t = (now_at.far, self.now) if now_at.inside else (best, best_t)
                elif self.now - best_t > NEARER_S:
                    return self._no("something is in the way to the cab")
                continue
            spot, best_t = None, self.now  # stand still, and see whether it is clear which car it is
            # A car beside or behind the camera is not in the picture: turn the camera to it.
            turn = 0.0 if abs(now_at.side) < 0.4 else math.copysign(0.3 + 0.2 * min(1.0, abs(now_at.side)), now_at.side)
            beside = self.now if beside is None else beside
            if self._boxes is not None and self._boxes[0] > max(beside, self.now - 1.0):
                clear = clear + 1 if only_car(self._boxes[1], now_at.side) else 0
                self._boxes = None
            if clear >= 3 and self.now - beside > 1.5:
                return True
            if self.now - beside > 12.0:
                return self._no("it is right beside the cab, but it is not clear which car that is")
        return self._no("the cab was not reached in time")

    def _towards(self, spot: minimap_icons.Spot | None) -> Pads:
        if spot is None:
            return Pads()
        pace = 1.0 if spot.far > 2 * BESIDE else 0.6
        return Pads(lx=pace * math.sin(spot.side), ly=pace * math.cos(spot.side), rx=0.5 * max(-1.0, min(1.0, spot.side)))

    def _get_in(self) -> Steps:
        yield from self._wait(0.3, lambda: False)  # stand first
        for _ in range(2):
            yield "Y"
            if (yield from self._wait(SIT_S, lambda: self.view.driver, 3)):
                return True
            if not (self.view.get_in and self.view.cab is not None):  # else the press got lost
                break
        return self._no("it is not clear whether the character got into the cab")

    def _ride(self) -> Steps:
        """Hands off until the character stands outside again."""
        end, seen = self.now + RIDE_S, self.now
        self.posture_n = 0
        while self.now < end:
            yield ""
            if self._fresh and self.view.driver:
                seen, self.posture_n = self.now, 0
            self.looks = self.now - seen > GONE_S
            if self.now - seen > GONE_S and self.posture == "foot" and self.posture_n >= 5:
                self.why = "the ride is over"
                return True
        return self._no(f"the ride was not over after {RIDE_S / 60:.0f} minutes; the character may still sit in the cab")
