#!/usr/bin/env python3
"""Print one version's section of CHANGELOG.md, for the GitHub Release page.

    python3 .github/scripts/release_notes.py 1.3.0

Prints everything between `## [1.3.0]` and the next `## [` heading, without
the heading itself and without the link definitions at the foot of the file.
Exits non-zero if the section is missing or empty, so a release whose
changelog was not written fails here and does not get a blank page.
"""

import pathlib
import re
import sys

CHANGELOG = pathlib.Path(__file__).resolve().parents[2] / "CHANGELOG.md"
LINK_DEFINITION = re.compile(r"^\[[^\]]+\]:\s")


def section(text: str, version: str) -> str:
    heading = f"## [{version}]"
    lines = []
    inside = False
    for line in text.splitlines():
        if line.startswith("## ["):
            if inside:
                break
            inside = line.startswith(heading)
            continue
        if inside and not LINK_DEFINITION.match(line):
            lines.append(line)
    return "\n".join(lines).strip()


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    version = sys.argv[1].removeprefix("v")
    notes = section(CHANGELOG.read_text(encoding="utf-8"), version)
    if not notes:
        print(f"CHANGELOG.md has no entries under ## [{version}]", file=sys.stderr)
        return 1
    print(notes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
