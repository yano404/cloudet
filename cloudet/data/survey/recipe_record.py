"""Read a recipe record saved in a project."""

from cloudet.data.formats import RECIPE
from cloudet.data.records import read_record


def read_recipe_record(path, *, contents=None):
    """Read the current recipe envelope and its recorded inputs."""
    return read_record(path, RECIPE, contents=contents)
