"""Project rules for the single photogrammetry name pattern."""

from dataclasses import dataclass
from functools import lru_cache
import re

PATTERN = "Z{sym}{face}{num}"

# Bound the patterns and per-rule expressions retained while testing edits.
_PATTERN_CACHE_ENTRIES = 128
_RULE_CACHE_ENTRIES = 512


@lru_cache(maxsize=_PATTERN_CACHE_ENTRIES)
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


@lru_cache(maxsize=_RULE_CACHE_ENTRIES)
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
    """One face letter with an explicit number range or the remaining numbers."""

    name: str
    letter: str
    numbers: str = "rest"

    def __post_init__(self):
        if not self.name.strip() or not re.fullmatch(r"[A-Z]", self.letter):
            raise ValueError("Give each face a name and one capital letter.")
        _number_ranges(self.numbers)

    def takes(self, number):
        """Check whether the marker falls in this face's explicit ranges."""
        ranges = _number_ranges(self.numbers)
        return number is not None and ranges is not None and any(lo <= number <= hi for lo, hi in ranges)

    @property
    def rest(self):
        """Identify the fallback face for its letter."""
        return _number_ranges(self.numbers) is None


@dataclass(frozen=True)
class ObjectRule:
    """The symbols and face rules associated with one object."""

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
    """A unique reading of a name under the project's rules."""

    symbol: str
    object_name: str
    direction: str | None
    face_name: str | None
    marker: int | None
    note: str = ""


@dataclass(frozen=True)
class NameRules:
    """Name-to-face rules for the project's photogrammetry points."""

    objects: tuple[ObjectRule, ...] = ()
    pattern: str = ""

    @classmethod
    def from_document(cls, doc):
        """Build the rules from their saved settings fields."""
        objects = tuple(ObjectRule(entry["name"], tuple(entry["symbols"]),
                                   tuple(FaceRule(**face) for face in entry.get("faces", ())))
                        for entry in doc.get("objects", ()))
        return cls(objects, doc.get("pattern", ""))

    @property
    def configured(self):
        """Check whether the pattern has enough rules to be used."""
        if not self.objects:
            return False
        try:
            parts = pattern_parts(self.pattern)
        except ValueError:
            return False
        return all(token != "face" for token, _ in parts) or any(rule.faces for rule in self.objects)

    def interpret(self, name):
        """Read one name, returning a diagnostic when a unique result is unavailable."""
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
                faces = [face for face in obj.faces if face.letter == direction]
                if direction is None:
                    candidates[obj.name, None, number] = NameMatch(symbol, obj.name, None, None, number)
                    continue
                picked = [face for face in faces if face.takes(number)] or [face for face in faces if face.rest]
                taken = {face.name: face for face in picked}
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
            targets = ", ".join(f"{match.object_name} › {match.face_name or '—'}" for match in candidates.values())
            return None, "ambiguous name: " + targets
        if problems:
            return None, problems[0]
        unknown = _expression(parts, None).fullmatch(name)
        if unknown and not any(unknown["sym"] in rule.symbols for rule in self.objects):
            return None, f"no object with {{sym}} {unknown['sym']}"
        return None, "name does not match the pattern"


@lru_cache(maxsize=_RULE_CACHE_ENTRIES)
def _expression(parts, symbol):
    fields = {
        "sym": re.escape(symbol) if symbol is not None else r"(?P<sym>[A-Z][A-Z0-9]*?)",
        "face": r"(?P<face>[A-Z])" if symbol is not None else "",
        "num": r"(?P<num>[0-9]+)",
    }
    return re.compile("".join(fields[token] if token is not None else re.escape(text) for token, text in parts))


def example_name_rules():
    """An editable illustration of aliases and number ranges for a face."""
    return NameRules((
        ObjectRule("Frame", ("FR", "FRM"), (
            FaceRule("left", "L"),
            FaceRule("end", "D"),
            FaceRule("end plate", "D", "21–24"),
        )),
        ObjectRule("Panel", ("PN",), (FaceRule("top", "T"),)),
    ), PATTERN)
