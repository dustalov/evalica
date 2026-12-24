#!/usr/bin/env python3
"""Check that version numbers are consistent across its definitions and, optionally, a release tag."""

import argparse
import re
import sys
from pathlib import Path


def normalize_version(version: str) -> str:
    """Write a Cargo version or a tag as Python does: 0.6.0-rc.2 as 0.6.0rc2."""
    return re.sub(r"[-.]?(?:rc|pre)\.?", "rc", version.partition("+")[0])


def main() -> int:
    """Compare the version numbers and return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="release tag to check against, e.g., v0.5.0")
    args = parser.parse_args()

    root = Path(__file__).parent.parent
    versions = {
        name: re.findall(r'^(?:__version__|version) = "(.+)"$', (root / name).read_text(), re.MULTILINE)[0]
        for name in ("Cargo.toml", "pyproject.toml", "python/evalica/__init__.py")
    }

    if args.tag is not None:
        versions["tag"] = args.tag.removeprefix("v")

    for name, version in versions.items():
        print(f"{name}: {version}")

    return int(len(set(map(normalize_version, versions.values()))) > 1)


if __name__ == "__main__":
    sys.exit(main())
