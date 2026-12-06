"""The project’s configured rules for interpreting photogrammetry names."""

from dataclasses import dataclass, field
import re


@dataclass(frozen=True)
class NameRules:
    symbols: dict[str, str] = field(default_factory=dict)
    directions: dict[str, str] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)

    @property
    def configured(self) -> bool:
        return bool(self.symbols and self.directions)

    def match(self, name: str):
        if not name.startswith("Z"):
            return None
        # Match the longest configured symbol that leaves a direction and two numbers.
        for written in sorted(self.symbols.keys() | self.aliases.keys(), key=lambda s: (-len(s), s)):
            if not name.startswith("Z" + written):
                continue
            rest = name[1 + len(written):]
            if not re.fullmatch(r"[A-Z]\d{2,}", rest) or rest[0] not in self.directions:
                continue
            symbol = self.aliases.get(written, written)
            if symbol in self.symbols:
                return symbol, rest[0]
        return None
