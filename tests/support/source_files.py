"""List Python sources for the tests that inspect code."""

from cloudet.data.osfiles import glob_files


def python_sources(root, pattern="**/*.py"):
    """List files in a stable order and skip operating-system metadata."""
    return sorted(path for path in glob_files(root, pattern) if path.is_file())
