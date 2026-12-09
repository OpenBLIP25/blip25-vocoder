#!/usr/bin/env python3
"""Keep the Python bindings in step with the crate they wrap.

`python/` is its own Cargo workspace, so it cannot inherit the version from the
root `[workspace.package]`. The version is therefore written three times there:
the package version in `python/Cargo.toml`, the exact pin on the path
dependency, and the two matching entries in `python/Cargo.lock`. A release that
bumps the root and forgets any of them would publish a wheel whose version does
not name the crate inside it.

What this checks:

  1. `python/Cargo.toml` carries the root crate's version
  2. its `blip25-vocoder` dependency is the in-repo path, pinned `=<version>`
  3. `python/Cargo.lock` agrees
  4. `python/PATENT_NOTICE.md` is the root notice, byte for byte

Run:  python3 .github/scripts/check_python_version.py
Fix:  python3 .github/scripts/check_python_version.py --write
"""

import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = ROOT / "python"
CRATE = "blip25-vocoder"
BINDINGS = "blip25-vocoder-py"


def load(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def problems() -> list[str]:
    want = load(ROOT / "Cargo.toml")["workspace"]["package"]["version"]
    manifest = load(PY / "Cargo.toml")
    found: list[str] = []

    have = manifest["package"]["version"]
    if have != want:
        found.append(f"python/Cargo.toml: version is {have}, the crate is {want}")

    dep = manifest["dependencies"].get(CRATE)
    if not isinstance(dep, dict) or dep.get("path") != "..":
        found.append(f'python/Cargo.toml: {CRATE} must be the path dependency ".."')
    elif dep.get("version") != f"={want}":
        found.append(
            f"python/Cargo.toml: {CRATE} is pinned {dep.get('version')!r}, "
            f"expected '={want}'"
        )

    locked = {p["name"]: p["version"] for p in load(PY / "Cargo.lock")["package"]}
    for name in (CRATE, BINDINGS):
        if locked.get(name) != want:
            found.append(f"python/Cargo.lock: {name} is {locked.get(name)}, expected {want}")

    if (PY / "PATENT_NOTICE.md").read_bytes() != (ROOT / "PATENT_NOTICE.md").read_bytes():
        found.append("python/PATENT_NOTICE.md differs from the root PATENT_NOTICE.md")

    return found


def write() -> None:
    want = load(ROOT / "Cargo.toml")["workspace"]["package"]["version"]
    path = PY / "Cargo.toml"
    text = path.read_text(encoding="utf-8")
    # The first `version = "…"` at the start of a line is the package's own.
    text = re.sub(r'(?m)^version = "[^"]*"', f'version = "{want}"', text, count=1)
    text = re.sub(
        rf'(?m)^({re.escape(CRATE)} = \{{ path = "\.\.", version = ")[^"]*(")',
        rf"\g<1>={want}\g<2>",
        text,
    )
    path.write_text(text, encoding="utf-8")
    shutil.copyfile(ROOT / "PATENT_NOTICE.md", PY / "PATENT_NOTICE.md")
    # Rewrites only the entries for the two local packages.
    subprocess.run(
        ["cargo", "update", "--manifest-path", str(PY / "Cargo.toml"), "--workspace"],
        check=True,
    )


def main() -> int:
    if "--write" in sys.argv[1:]:
        write()
    found = problems()
    for line in found:
        print(f"  FAIL  {line}")
    if found:
        print("\nrun: python3 .github/scripts/check_python_version.py --write")
        return 1
    print("  ok    the Python bindings carry the crate's version")
    return 0


if __name__ == "__main__":
    sys.exit(main())
