"""Project rules for the single photogrammetry name pattern."""

from dataclasses import dataclass, field
import re

PATTERN = "Z{sym}{face}{num}"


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
    direction: str
    face_name: str
    marker: int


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
        return self.pattern == PATTERN and bool(self.symbols and self.directions)

    def symbol_rows(self):
        for symbol, forms in self.symbols.items():
            for rule in forms if isinstance(forms, tuple) else (forms,):
                yield symbol, rule

    def interpret(self, name):
        if not self.configured:
            return None, "no name rules"
        candidates = []
        known_symbol = False
        for symbol, rule in self.symbol_rows():
            prefix = "Z" + symbol
            if not name.startswith(prefix):
                continue
            known_symbol = True
            letters = "|".join(re.escape(letter) for letter in self.directions)
            pattern = (rf"(?P<letter>{letters})(?P<face>[0-9]{{{rule.face_digits}}})"
                       rf"(?P<num>[0-9]{{{rule.num_digits_min},{rule.num_digits_max}}})")
            matched = re.fullmatch(pattern, name[len(prefix):])
            if matched is None:
                continue
            number = int(matched["num"])
            if rule.num_min is not None and number < rule.num_min or rule.num_max is not None and number > rule.num_max:
                continue
            face = self.directions[matched["letter"]]
            if matched["face"]:
                face += " " + matched["face"]
            candidates.append(NameMatch(symbol, rule.object_name, matched["letter"], face, number))
        candidates = list(dict.fromkeys(candidates))
        if len(candidates) == 1:
            return candidates[0], ""
        if candidates:
            return None, "ambiguous: " + ", ".join(f"{c.object_name} › {c.face_name} / {c.marker}" for c in candidates)
        return None, "wrong form" if known_symbol else "no configured symbol"
