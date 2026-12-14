"""Investigation codes stored with comparisons of survey geometry."""

from enum import Enum


class Investigation(str, Enum):
    """Identify what differed or why a comparison was unavailable."""

    PHOTO_POINTS = "photo_points"
    PHOTO_ASSIGNMENTS = "photo_assignments"
    REGIONS = "regions"
    REGISTER = "register"
    UNAVAILABLE = "comparison_unavailable"
    ONE_SOURCE = "one_source"
