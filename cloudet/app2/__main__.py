"""``python -m cloudet.app2 <project>``: the new window on a project (the current window: ``cloudet <project>``)."""

from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m cloudet.app2", description=__doc__)
    p.add_argument("project_dir", help="the project folder (scans.json)")
    args = p.parse_args(argv)
    from cloudet.app2.window import run

    return run(args.project_dir)


if __name__ == "__main__":
    sys.exit(main())
