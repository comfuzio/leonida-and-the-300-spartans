"""Short lines of text in the game's menus, read with drawn letters: no font file, no model, no AI.

The game's fonts are not known, so single letters are often mistaken (o for 0, l for I). Nobody should ask what a line
says, but how well it fits a name that is expected there (``fits``), and take it only when no other name fits as well.
Distances are the exception: ``distance`` says how far at least and at most.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789&"
_GLYPH = (16, 22)
DOUBT = 0.05  # a digit that is so nearly as likely may be the right one as well
_ALIKE = str.maketrans({"0": "o", "1": "l", "i": "l", "j": "l", "5": "s", "8": "b", "2": "z", "|": "l", "q": "o"})


@dataclass
class Mark:
    """One letter of a line, looked at as if it had to be a digit."""
    digits: str  # the likeliest digit, and all others that it may be as well; "" for a dot
    first: bool  # a new word begins here
    high: float  # in heights of a capital letter
    wide: float


@dataclass
class Line:
    text: str
    x: int
    y: int
    w: int
    h: int
    sure: float  # mean likeness of its letters
    marks: list[Mark] = field(default_factory=list)


def _norm(a: np.ndarray) -> np.ndarray:
    a = cv2.resize(a, _GLYPH, interpolation=cv2.INTER_AREA if a.shape[0] > _GLYPH[1] else cv2.INTER_LINEAR).astype(np.float32)
    a -= a.mean()
    return (a / (float(np.linalg.norm(a)) or 1.0)).ravel()


@lru_cache(maxsize=1)
def _letters() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Every character in fonts that need no file: picture, shape (width for height), top and height in capital heights."""
    pics, wide, top, tall, names = [], [], [], [], []
    for font in (300, 450, 650, 850, "pillow", "pillow bold"):
        def ink(c: str, font=font) -> np.ndarray:
            page = np.zeros((150, 170), np.uint8)
            if isinstance(font, str):
                im = Image.fromarray(page)
                ImageDraw.Draw(im).text((30, 15), c, fill=255, font=ImageFont.load_default(80), stroke_width=3 * ("bold" in font))
                return np.array(im)
            cv2.putText(page, c, (30, 100), 255, cv2.FontFace("sans"), 75, font)
            return page
        _, y0, _, cap = cv2.boundingRect(ink("H"))
        for c in CHARS:
            m = ink(c)
            x, y, w, h = cv2.boundingRect(m)
            pics.append(_norm(m[y:y + h, x:x + w]))
            wide.append(np.log(w / h))
            top.append((y - y0) / cap)
            tall.append(h / cap)
            names.append(c)
    return np.array(pics), np.array(wide), np.array(top), np.array(tall), names


def _boxes(g: np.ndarray, level: float) -> list[tuple[int, int, int, int]]:
    """Letters in a picture with bright text, from left to right. The dot of an i belongs to its stem."""
    stats = cv2.connectedComponentsWithStats((g >= level).astype(np.uint8), connectivity=8)[2][1:]
    b = sorted((int(x), int(y), int(w), int(h)) for x, y, w, h, n in stats if n >= 3 and w < 3 * g.shape[0])
    out: list[tuple[int, int, int, int]] = []
    for x, y, w, h in b:
        if out:
            px, py, pw, ph = out[-1]
            if min(px + pw, x + w) - max(px, x) > 0.6 * min(w, pw):  # one above the other
                x0, y0 = min(px, x), min(py, y)
                out[-1] = x0, y0, max(px + pw, x + w) - x0, max(py + ph, y + h) - y0
                continue
        out.append((x, y, w, h))
    return out


def read(gray: np.ndarray, dark: bool = False, chars: str = CHARS) -> Line | None:
    """The one line of text in this strip. ``dark``: dark letters on a bright bar."""
    if gray.size == 0:
        return None
    k = 48 / gray.shape[0]
    g = cv2.resize(255 - gray if dark else gray, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    low, high = np.percentile(g, 40), np.percentile(g, 99.5)
    if high - low < 50:
        return None
    b = [v for v in _boxes(g, (low + high) / 2) if v[3] < 0.95 * g.shape[0]]
    tall = [v for v in b if v[3] > 0.2 * g.shape[0]]
    if not tall:
        return None
    y0 = float(np.percentile([v[1] for v in tall], 15))
    base = float(np.median([v[1] + v[3] for v in tall]))
    cap = base - y0
    if cap < 8:
        return None
    pics, wide, top, high_, names = _letters()
    ok = np.array([n in chars for n in names])
    numbers = np.array([n.isdigit() for n in names])
    text, sure, last, marks = "", [], None, []
    for x, y, w, h in b:
        if h < 0.35 * cap:
            if y > base - 0.35 * cap and w < 0.4 * cap and text:
                text += "."
                marks.append(Mark("", False, h / cap, w / cap))
                last = x + w
            continue
        n = _norm(g[y:y + h, x:x + w])
        like = pics @ n - 0.25 * np.abs(wide - np.log(w / h)) - 0.6 * np.abs(top - (y - y0) / cap) - 0.6 * np.abs(high_ - h / cap)
        first = last is None or x - last > 0.28 * cap
        marks.append(Mark(_digits(like, numbers, names), first, h / cap, w / cap))
        like[~ok] = -9
        i = int(like.argmax())
        if first and last is not None:
            text += " "
        text += names[i]
        sure.append(float(like[i]))
        last = x + w
    if not sure:
        return None
    return Line(text, round(b[0][0] / k), round(b[0][1] / k), round((b[-1][0] + b[-1][2] - b[0][0]) / k), round(cap / k), float(np.mean(sure)), marks)


def _digits(like: np.ndarray, numbers: np.ndarray, names: list[str]) -> str:
    best: dict[str, float] = {}
    for i in np.flatnonzero(numbers):
        best[names[i]] = max(best.get(names[i], -9.0), float(like[i]))
    ranked = sorted(best, key=best.__getitem__, reverse=True)
    return "".join(d for d in ranked if best[d] > best[ranked[0]] - DOUBT)


def plain(text: str) -> str:
    """Only what can be told apart: "24/7 Gas - Key Lento" and "247 GAS KEY LENTO" are the same."""
    return "".join(c for c in text.lower().translate(_ALIKE) if c.isalnum())


def fits(line: str, name: str) -> float:
    """0..1: how well what was read fits this name."""
    a, b = plain(line), plain(name)
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


# ------------------------------------------------------------------ "0.85 mi" under a place on the map
UNITS = {"mi": 1609.0, "ft": 0.305, "km": 1000.0, "m": 1.0}
_CAP = 24  # height of a digit in the enlarged picture
_RIM = 4  # of the dark line round every letter
_GAP = 3  # between two letters
_WIDTH = {"1": 0.27, ".": 0.14, "mi": 1.17, "ft": 0.85, "km": 1.25, "m": 0.75, "i": 0.17}  # for the height of a digit; else 0.5


@lru_cache(maxsize=1)
def _rimmed() -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Digits and units as they stand on the map: narrow, white, with a dark rim. With masks: only letter and rim count."""
    out: dict[str, list] = {}
    for c in [*"0123456789.i", *UNITS]:
        for font in (350, 500, 650, "pillow"):
            page = np.zeros((150, 260), np.uint8)
            if font == "pillow":
                im = Image.fromarray(page)
                draw = ImageDraw.Draw(im)
                draw.text((30, 15), c, fill=255, font=ImageFont.load_default(80), stroke_width=2)
                page = np.array(im)
                cap = 80 * 0.72
            else:
                cv2.putText(page, c, (30, 100), 255, cv2.FontFace("sans"), 75, font)
                ref = np.zeros_like(page)
                cv2.putText(ref, "0", (30, 100), 255, cv2.FontFace("sans"), 75, font)
                cap = cv2.boundingRect(ref)[3]
            x, y, w, h = cv2.boundingRect(page)
            high = max(3, round(h / cap * _CAP)) if c in ".mi" or c in UNITS else _CAP
            wide = max(3, round(_WIDTH.get(c, 0.5) * _CAP))
            ink = cv2.resize(page[y:y + h, x:x + w], (wide, min(high, _CAP + 2)), interpolation=cv2.INTER_AREA)
            pic = np.zeros((_CAP + 2 + 2 * _RIM, wide + 2 * _RIM), np.uint8)
            pic[pic.shape[0] - _RIM - ink.shape[0]:pic.shape[0] - _RIM, _RIM:_RIM + wide] = ink
            mask = cv2.dilate((pic > 90).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * _RIM + 1,) * 2))
            out.setdefault(c, []).append((cv2.GaussianBlur(pic, (3, 3), 0).astype(np.float32), mask.astype(np.float32)))
    return out


@lru_cache(maxsize=3)  # the three sizes of distance()
def _spectra(h: int, w: int) -> tuple[int, int, list]:
    """The letters of _rimmed() as frequencies, for a picture of this size."""
    high, wide = cv2.getOptimalDFTSize(h), cv2.getOptimalDFTSize(w)
    out = []
    for c, pics in _rimmed().items():
        for p, mask in pics:
            n = float(mask.sum())
            level = mask * (p - float((p * mask).sum()) / n)
            letter, where = np.zeros((2, high, wide), np.float32)
            letter[:p.shape[0], :p.shape[1]], where[:p.shape[0], :p.shape[1]] = level, mask
            out.append((c, p.shape, n, float((level * level).sum()), cv2.dft(letter), cv2.dft(where)))
    return high, wide, out


def _likeness(g: np.ndarray) -> dict[str, np.ndarray]:
    """How like each letter is at every place: cv2.matchTemplate with TM_CCOEFF_NORMED and a mask, the best of all fonts.
    In a quarter of its time, because the picture is turned into frequencies once and not for every letter."""
    h, w = g.shape
    high, wide, letters = _spectra(h, w)
    page = np.zeros((high, wide), np.float32)
    page[:h, :w] = (g - float(g.mean())) / 64  # small numbers, or the squares lose their last digits
    plain, squares = cv2.dft(page), cv2.dft(page * page)
    like: dict[str, np.ndarray] = {}
    for c, (ph, pw), n, power, letter, where in letters:
        def back(a: np.ndarray, b: np.ndarray, rows: int = h - ph + 1, columns: int = w - pw + 1) -> np.ndarray:
            return cv2.dft(cv2.mulSpectrums(a, b, 0, conjB=True), flags=cv2.DFT_INVERSE | cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT,
                           nonzeroRows=rows)[:rows, :columns]
        light = back(plain, where)
        spread = back(squares, where) - light * light / n
        flat = spread < 0.05  # less than one level of grey: nothing is written there
        score = np.where(flat, 0.0, back(plain, letter) / np.sqrt(np.where(flat, 1.0, spread) * power))
        like[c] = np.maximum(like[c], score) if c in like else score
    return like


def distance(frame: np.ndarray, digit: float) -> tuple[float, float, str] | None:
    """The line like "0.85 mi" or "55 ft" in this small colour picture -> metres at least, metres at most (the same when
    it is clear; endless when it is only faint), and the likeliest reading. Its letters are white with a dark rim, on
    any map, and stand in the middle
    of it. ``digit``: how high a digit is there, in pixels, more or less. None when nothing looks like such a line."""
    best: dict[str, float] = {}
    for size in (0.94, 1.0, 1.06):
        for text, score in _readings(frame, _CAP / (digit * size)):
            best[text] = max(score, best.get(text, 0.0))
    ranked = sorted(best, key=best.__getitem__, reverse=True)
    if not ranked or best[ranked[0]] < FAINT:
        return None
    top = ranked[0]
    faint = best[top] < LIKE
    may_be = [t for t in ranked if (best[top] - best[t]) * len(top) < (3 * CLEAR if faint else CLEAR)
              or t.endswith(top) and best[t] > best[top] - 0.06]  # "39 ft" may be the end of "539 ft"
    metres = [float(number) * UNITS[unit] for number, unit in map(str.split, may_be)]
    return min(metres), float("inf") if faint else max(metres), top


def _readings(frame: np.ndarray, k: float) -> list[tuple[str, float]]:
    g = cv2.resize(frame.min(2), None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 0.8 else cv2.INTER_CUBIC).astype(np.float32)
    g = cv2.copyMakeBorder(g, 0, 0, 2 * _RIM, 60, cv2.BORDER_REPLICATE)
    if g.shape[0] <= _CAP + 2 + 2 * _RIM:
        return []
    like = _likeness(g)
    middle = frame.shape[1] * k / 2 + _RIM
    size = min(like[c].shape[1] for c in "023456789")
    digits = np.max([like[c][:, :size] for c in "0123456789"], axis=0)
    rows = np.argsort(np.sort(digits, axis=1)[:, -6:].sum(1))[::-1][:3]  # the line stands in one of these
    return [(text, score) for y in rows
            for score, text in _along({c: m[y] for c, m in like.items()}, middle) if _AMOUNT.fullmatch(text)]


# Miles and kilometres have a point, feet and metres have none, as recorded: 0.85 mi, 2.57 mi, 55 ft.
_AMOUNT = re.compile(r"(?:0|[1-9]\d?)\.\d{1,2} (?:mi|km)|(?:0|[1-9]\d{0,2}) (?:ft|m)")  # longer ways are shown in mi or km
LIKE, FAINT, CLEAR = 0.70, 0.60, 0.05  # the mean likeness of all characters; how much better than any other reading, in one character


def _along(like: dict[str, np.ndarray], middle: float) -> list[tuple[float, str]]:
    """The likeliest readings of one line: digits, perhaps a point and more digits, a space, a unit."""
    size = {c: round(_WIDTH.get(c, 0.5) * _CAP) for c in like}

    def at(c: str, x: int, spread: int = 2) -> tuple[float, int]:
        m = like[c][max(0, x - spread):x + spread + 1]
        return (float(m.max()), max(0, x - spread) + int(m.argmax())) if len(m) else (0.0, x)

    digits = "0123456789"
    first = np.max([like[c][:len(like["0"])] if len(like[c]) >= len(like["0"]) else np.pad(like[c], (0, len(like["0"]) - len(like[c])))
                    for c in digits], axis=0)
    starts = [x for x in range(len(first)) if first[x] > 0.55 and first[x] == first[max(0, x - 3):x + 4].max()]
    done = []
    for x0 in starts:
        # A digit right before it, or one with a point in between: this is not where the number begins.
        early = max(at(c, x0 - size[c] - gap)[0] for c in digits for gap in (_GAP, 2 * _GAP + size["."]))
        beam = [(0.0, "", x0)]
        for _ in range(7):
            more = []
            for total, text, x in beam:
                for c in digits + ("." if text and "." not in text else ""):
                    s, at_x = at(c, x, 3 if text.endswith(".") else 2)
                    if s > 0.45:
                        more.append((total + s, text + c, at_x + size[c] + _GAP))
                if text and text[-1] != ".":
                    for u in UNITS:
                        s, end = at(u, x + round(0.2 * _CAP), 4)
                        if s > 0.5:
                            beside = abs((x0 + end + size[u]) / 2 - middle) / _CAP
                            late = at("i", end + size[u] + _GAP)[0] if u == "m" else 0.0
                            more_there = max(0.0, early - 0.5) + 0.3 * max(0.0, late - 0.5)
                            done.append(((total + 2 * s) / (len(text) + 2) - 0.12 * beside - more_there, f"{text} {u}"))
            beam = sorted(more, reverse=True)[:12]
    return done

# ------------------------------------------------------------------ "$190" on the phone
_TALL = 32  # height of a digit in the enlarged picture


@lru_cache(maxsize=1)
def _money() -> dict[str, list[tuple[np.ndarray, int]]]:
    """Digits, "$" and the bracket in the shapes of the phone: pictures with some room round them, and how far it is to
    the next character."""
    out: dict[str, list] = {}
    for thick in (1, 4):
        font = ImageFont.load_default(100)
        box = font.getbbox("0", stroke_width=thick)
        for size in (0.94, 1.0, 1.06):
            k = _TALL * size / (box[3] - box[1])
            for c in "($0123456789)":
                page = Image.new("L", (260, 200), 0)
                ImageDraw.Draw(page).text((60, 30), c, fill=255, font=font, stroke_width=thick)
                top = 30 + box[1]
                a = np.array(page)[top - 22:top + box[3] - box[1] + 22, 52:round(68 + font.getlength(c))]
                pic = cv2.GaussianBlur(cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (0, 0), 1.6).astype(np.float32)
                out.setdefault(c, []).append((pic, round(font.getlength(c) * k)))
    return out


def dollars(gray: np.ndarray, digit: float, bracket: bool) -> dict[int, float]:
    """An amount like "$190" in this strip -> what it may be, and how like it is. ``digit``: how high a digit is there,
    more or less. ``bracket``: it stands in brackets, else alone. Empty when nothing looks like it."""
    k = _TALL / digit
    g = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC).astype(np.float32)
    g = cv2.copyMakeBorder(g, 6, 6, 12, 60, cv2.BORDER_REPLICATE)
    out: dict[int, float] = {}
    low, high = np.percentile(g, 30), np.percentile(g, 99.5)
    if high - low < 25:
        return {}
    for i in range(len(_money()["$"])):
        if g.shape[0] <= _money()["$"][i][0].shape[0]:
            return {}
        like = {c: np.nan_to_num(cv2.matchTemplate(g, v[i][0], cv2.TM_CCOEFF_NORMED)) for c, v in _money().items()}
        step = {c: v[i][1] for c, v in _money().items()}
        starts = sorted(np.argwhere(like["$"] > 0.5).tolist(), key=lambda p: -like["$"][p[0], p[1]])[:3]
        for y0, x0 in starts:
            def at(c: str, x: int, like=like, y0=y0) -> tuple[float, int]:
                m = like[c][max(0, y0 - 2):y0 + 3, max(0, x - 3):x + 4]
                if not m.size:
                    return 0.0, x
                return float(m.max()), max(0, x - 3) + int(m.max(0).argmax())
            # Nothing may be missing at the front: "$385" must not pass for "$85".
            if bracket:
                front = at("(", x0 - step["("])[0]
            else:
                before = g[8:-8, max(0, x0 + 1 - _TALL // 2):x0 + 1]
                front = 1.0 if before.size and before.max() < low + 0.35 * (high - low) else 0.0
            if front < 0.4:
                continue
            beam = [(like["$"][y0, x0], "", x0 + step["$"])]
            for _ in range(5):
                more = []
                for total, text, x in beam:
                    if text:
                        if bracket:
                            end = at(")", x)[0]
                        else:
                            rest = g[8:-8, x + 12:x + 12 + _TALL // 2]
                            end = 1.0 if rest.size and rest.max() < low + 0.35 * (high - low) else 0.0
                        if end > 0.5:
                            score = (total + end) / (len(text) + 2)
                            out[int(text)] = max(score, out.get(int(text), 0.0))
                    for c in "0123456789":
                        s, x1 = at(c, x)
                        if s > 0.45 and (text or c != "0") and len(text) < 4:
                            more.append((total + s, text + c, x1 + step[c]))
                beam = sorted(more, reverse=True)[:12]
    return out
