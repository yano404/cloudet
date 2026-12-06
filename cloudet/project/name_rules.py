"""Project rules for the single photogrammetry name pattern."""

from dataclasses import dataclass, field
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


@dataclass(frozen=True)
class SymbolRule:
    object_name: str
    face_digits: int = 0
    num_digits_min: int = 1
    num_digits_max: int = 2
    num_min: int | None = None
    num_max: int | None = None

    def __post_init__(self):
        if not self.object_name.strip() or not 0 <= self.face_digits <= 12:
            raise ValueError("Enter an object and a valid face digit count (0–12).")
        if not 1 <= self.num_digits_min <= self.num_digits_max <= 12:
            raise ValueError("Enter an ordered marker digit range (1–12).")
        if (self.num_min is not None and self.num_min < 0 or self.num_max is not None and self.num_max < 0
                or self.num_min is not None and self.num_max is not None and self.num_max < self.num_min):
            raise ValueError("Enter an ordered, non-negative marker value range.")


@dataclass(frozen=True)
class NameMatch:
    symbol: str
    object_name: str
    direction: str | None
    face_name: str | None
    marker: int | None


@dataclass(frozen=True)
class NameRules:
    symbols: dict[str, SymbolRule | tuple[SymbolRule, ...]] = field(default_factory=dict)
    directions: dict[str, str] = field(default_factory=dict)
    pattern: str = ""

    @classmethod
    def from_document(cls, doc):
        standard = doc.get("symbols", {})
        if all(isinstance(row, (dict, list)) for row in standard.values()) and "aliases" not in doc:
            return cls({symbol: SymbolRule(**row) if isinstance(row, dict) else tuple(SymbolRule(**r) for r in row)
                        for symbol, row in standard.items()},
                       doc.get("directions", {}), doc.get("pattern", ""))
        return cls.from_legacy(standard, doc.get("directions", {}), doc.get("aliases", {}))

    @classmethod
    def from_legacy(cls, symbols, directions, aliases):
        def rule(symbol, name):
            named_face = symbol in ("B1", "B2", "TX")
            return SymbolRule(name, int(named_face), 1, 1 if named_face else 2)

        rows = {symbol: rule(symbol, name) for symbol, name in symbols.items()}
        for written, canonical in aliases.items():
            rows[written] = rule(canonical, symbols.get(canonical, canonical))
        return cls(rows, dict(directions), PATTERN if rows else "")

    @property
    def configured(self):
        if not self.symbols:
            return False
        try:
            parts = pattern_parts(self.pattern)
        except ValueError:
            return False
        return bool(self.directions) or all(token != "face" for token, _ in parts)

    def symbol_rows(self):
        for symbol, forms in self.symbols.items():
            for rule in forms if isinstance(forms, tuple) else (forms,):
                yield symbol, rule

    def interpret(self, name):
        if not self.configured:
            return None, "no name rules"
        parts = pattern_parts(self.pattern)
        letters = "|".join(re.escape(letter) for letter in self.directions)
        candidates = []
        known_symbol = False
        for symbol, rule in self.symbol_rows():
            fields = {
                "sym": re.escape(symbol),
                "face": rf"(?P<letter>{letters})(?P<face>[0-9]{{{rule.face_digits}}})",
                "num": rf"(?P<num>[0-9]{{{rule.num_digits_min},{rule.num_digits_max}}})",
            }
            fragments = [fields[token] if token else re.escape(text) for token, text in parts]
            matched = re.fullmatch("".join(fragments), name)
            if matched is None:
                if not known_symbol:
                    prefix = []
                    for (token, _), fragment in zip(parts, fragments):
                        if token == "sym":
                            prefix.append(fragment)
                            break
                        prefix.append({"face": r"[A-Z][0-9]*", "num": r"[0-9]+"}.get(token, fragment))
                    known_symbol = re.match("".join(prefix), name) is not None
                continue
            known_symbol = True
            groups = matched.groupdict()
            number = int(groups["num"]) if "num" in groups else None
            if number is not None and (rule.num_min is not None and number < rule.num_min
                                       or rule.num_max is not None and number > rule.num_max):
                continue
            direction = groups.get("letter")
            face = self.directions[direction] if direction is not None else None
            if face is not None and groups["face"]:
                face += " " + groups["face"]
            candidates.append(NameMatch(symbol, rule.object_name, direction, face, number))
        candidates = list(dict.fromkeys(candidates))
        if len(candidates) == 1:
            return candidates[0], ""
        if candidates:
            return None, "ambiguous: " + ", ".join(f"{c.object_name} › {c.face_name or '—'} / {c.marker if c.marker is not None else '—'}" for c in candidates)
        return None, "wrong form" if known_symbol else "no configured symbol"
