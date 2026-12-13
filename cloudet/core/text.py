"""Format counts for user messages."""


def counted(count: int, singular: str, plural: str | None = None) -> str:
    """Format a count with the matching form of its noun."""
    noun = singular if count == 1 else plural or f"{singular}s"
    return f"{count} {noun}"
