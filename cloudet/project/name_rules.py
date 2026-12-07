"""Project rules for the single photogrammetry name pattern."""

from dataclasses import dataclass
from functools import lru_cache
import re

PATTERN = "Z{sym}{face}{num}"


@lru_cache(maxsize=128)
def pattern_parts(pattern: str) -> tuple[tuple[str | None, str], ...]:
    """Split the pattern into named fields and literal runs, validating its fields."""
    parts = []
    seen = set()
    for text in re.split(r"(\{[^{}]*\})", pattern):
        if not text:
            continue
        if text.startswith("{") and text.endswith("}") and text.count("{") == text.count("}") == 1:
            token = text[1:-1]
            if token not in ("sym", "face", "num"):
                raise ValueError(f"Unknown name pattern part {text}. Use {{sym}}, {{face}} or {{num}}.")
            if token in seen:
                raise ValueError(f"Name pattern part {text} appears more than once.")
            seen.add(token)
            parts.append((token, ""))
        elif "{" in text or "}" in text:
            raise ValueError("Use matching braces around name pattern parts.")
        else:
            parts.append((None, text))
    if "sym" not in seen:
        raise ValueError("The name pattern must include {sym}.")
    return tuple(parts)


@lru_cache(maxsize=512)
def _number_ranges(text):
    if text.casefold() == "rest":
        return None
    ranges = []
    for part in re.split(r"[,·]", text):
        match = re.fullmatch(r"\s*([0-9]+)(?:\s*(?:[-–—…]|\.\.\.)\s*([0-9]+))?\s*", part)
        if match is None:
            raise ValueError("Use numbers separated by , or ·, ranges (11-13, 11–13, 11...13, 11…13), or rest.")
        low = int(match[1])
        high = int(match[2]) if match[2] else low
        if low > high:
            raise ValueError("A number range must run from lowest to highest.")
        ranges.append((low, high))
    return tuple(ranges)


@dataclass(frozen=True)
class FaceRule:
    name: str
    letter: str
    numbers: str = "rest"

    def __post_init__(self):
        if not self.name.strip() or not re.fullmatch(r"[A-Z]", self.letter):
            raise ValueError("Give each face a name and one capital letter.")
        _number_ranges(self.numbers)

    def takes(self, number):
        ranges = _number_ranges(self.numbers)
        return number is not None and ranges is not None and any(lo <= number <= hi for lo, hi in ranges)

    @property
    def rest(self):
        return _number_ranges(self.numbers) is None


@dataclass(frozen=True)
class ObjectRule:
    name: str
    symbols: tuple[str, ...]
    faces: tuple[FaceRule, ...] = ()

    def __post_init__(self):
        if not self.name.strip() or not self.symbols or any(
            not re.fullmatch(r"[A-Z][A-Z0-9]*", symbol) for symbol in self.symbols
        ):
            raise ValueError("Give each object a name and a symbol in capitals and digits.")


@dataclass(frozen=True)
class NameMatch:
    symbol: str
    object_name: str
    direction: str | None
    face_name: str | None
    marker: int | None
    note: str = ""


@dataclass(frozen=True)
class NameRules:
    objects: tuple[ObjectRule, ...] = ()
    pattern: str = ""

    @classmethod
    def from_document(cls, doc):
        objects = tuple(ObjectRule(o["name"], tuple(o["symbols"]),
                                   tuple(FaceRule(**f) for f in o.get("faces", ())))
                        for o in doc.get("objects", ()))
        return cls(objects, doc.get("pattern", ""))

    @property
    def configured(self):
        if not self.objects:
            return False
        try:
            parts = pattern_parts(self.pattern)
        except ValueError:
            return False
        return all(token != "face" for token, _ in parts) or any(o.faces for o in self.objects)

    def interpret(self, name):
        if not self.configured:
            return None, "no name rules"
        parts = pattern_parts(self.pattern)
        candidates, problems = {}, []
        for obj in self.objects:
            for symbol in obj.symbols:
                matched = _expression(parts, symbol).fullmatch(name)
                if matched is None:
                    continue
                groups = matched.groupdict()
                direction = groups.get("face")
                number = int(groups["num"]) if "num" in groups else None
                faces = [f for f in obj.faces if f.letter == direction]
                if direction is None:
                    candidates[obj.name, None, number] = NameMatch(symbol, obj.name, None, None, number)
                    continue
                picked = [f for f in faces if f.takes(number)] or [f for f in faces if f.rest]
                taken = {f.name: f for f in picked}
                if len(taken) > 1:
                    return None, f"{obj.name} · {number if number is not None else direction} in two faces: {', '.join(taken)}"
                if not taken:
                    problems.append(f"{obj.name} has no face with {{face}} {direction}" if not faces else
                                    f"{obj.name} · no face takes marker {number} for {{face}} {direction}")
                    continue
                face = next(iter(taken.values()))
                note = f"{number} in {face.numbers}" if not face.rest else "rest"
                candidates[obj.name, face.name, number] = NameMatch(symbol, obj.name, direction, face.name, number, note)
        if len(candidates) == 1:
            return next(iter(candidates.values())), ""
        if candidates:
            targets = ", ".join(f"{m.object_name} › {m.face_name or '—'}" for m in candidates.values())
            return None, "ambiguous name: " + targets
        if problems:
            return None, problems[0]
        unknown = _expression(parts, None).fullmatch(name)
        if unknown and not any(unknown["sym"] in o.symbols for o in self.objects):
            return None, f"no object with {{sym}} {unknown['sym']}"
        return None, "name does not match the pattern"


@lru_cache(maxsize=512)
def _expression(parts, symbol):
    fields = {
        "sym": re.escape(symbol) if symbol is not None else r"(?P<sym>[A-Z][A-Z0-9]*?)",
        "face": r"(?P<face>[A-Z])" if symbol is not None else "",
        "num": r"(?P<num>[0-9]+)",
    }
    return re.compile("".join(fields[token] if token is not None else re.escape(text) for token, text in parts))


def example_name_rules():
    """The editable example offered by R10b's Load example button."""
    faces = tuple(FaceRule(name, letter) for letter, name in (
        ("L", "left"), ("R", "right"), ("T", "top"), ("U", "upstream"), ("D", "downstream"), ("B", "bottom"),
    ))
    examples = (
        ("COVER", ("COVER",)), ("BASE", ("BASE",)), ("Block One", ("B1",)), ("Duct between blocks", ("BD", "DB")),
        ("Block Two", ("B2",)), ("Rail", ("TX",)), ("BOX", ("BOX",)), ("Panel One", ("F1",)), ("Panel Two", ("F2",)),
        ("Rear Bracket", ("HP",)), ("Front Bracket", ("HF",)), ("POST", ("POST",)), ("Inner Stand", ("HME",)), ("Outer Stand", ("HMP",)),
        ("Outer Frame", ("NBP",)), ("Inner Frame", ("NBL",)), ("FRAME", ("SQ",)),
    )
    extra = {"Block One": FaceRule("downstream flange", "D", "21, 22, 24"),
             "Panel One": FaceRule("left plate", "L", "12, 13, 17, 18")}
    return NameRules(tuple(ObjectRule(name, symbols, (*faces, extra[name]) if name in extra else faces)
                           for name, symbols in examples), PATTERN)
