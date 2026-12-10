#!/usr/bin/env python3
"""Keep the browser packages in step with the crate they wrap.

`wasm/` is its own Cargo workspace, so it cannot inherit the version from the
root `[workspace.package]`. `wasm/npm/build.mjs` stamps the version in
`wasm/Cargo.toml` into both npm packages, so that file is what decides the
version on npm. A release that bumps the root and forgets it would publish npm
packages whose version does not name the crate inside them.

What this checks:

  1. `wasm/Cargo.toml` carries the root crate's version
  2. its `blip25-vocoder` dependency is the in-repo path, pinned `=<version>`
  3. `wasm/Cargo.lock` agrees

The licence and the legal notices are not checked here because `wasm/` holds no
copies of them: the build copies the root files into each package.

Run:  python3 .github/scripts/check_wasm_version.py
Fix:  python3 .github/scripts/check_wasm_version.py --write
"""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WASM = ROOT / "wasm"
CRATE = "blip25-vocoder"
BINDINGS = "blip25-vocoder-wasm"


def load(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def problems() -> list[str]:
    want = load(ROOT / "Cargo.toml")["workspace"]["package"]["version"]
    manifest = load(WASM / "Cargo.toml")
    found: list[str] = []

    have = manifest["package"]["version"]
    if have != want:
        found.append(f"wasm/Cargo.toml: version is {have}, the crate is {want}")

    dep = manifest["dependencies"].get(CRATE)
    if not isinstance(dep, dict) or dep.get("path") != "..":
        found.append(f'wasm/Cargo.toml: {CRATE} must be the path dependency ".."')
    elif dep.get("version") != f"={want}":
        found.append(
            f"wasm/Cargo.toml: {CRATE} is pinned {dep.get('version')!r}, "
            f"expected '={want}'"
        )

    locked = {p["name"]: p["version"] for p in load(WASM / "Cargo.lock")["package"]}
    for name in (CRATE, BINDINGS):
        if locked.get(name) != want:
            found.append(f"wasm/Cargo.lock: {name} is {locked.get(name)}, expected {want}")

    return found


def write() -> None:
    want = load(ROOT / "Cargo.toml")["workspace"]["package"]["version"]
    path = WASM / "Cargo.toml"
    text = path.read_text(encoding="utf-8")
    # The first `version = "…"` at the start of a line is the package's own.
    text = re.sub(r'(?m)^version = "[^"]*"', f'version = "{want}"', text, count=1)
    text = re.sub(
        rf'(?m)^({re.escape(CRATE)} = \{{ path = "\.\.", version = ")[^"]*(")',
        rf"\g<1>={want}\g<2>",
        text,
    )
    path.write_text(text, encoding="utf-8")
    # Rewrites only the entries for the two local packages.
    subprocess.run(
        ["cargo", "update", "--manifest-path", str(WASM / "Cargo.toml"), "--workspace"],
        check=True,
    )


def main() -> int:
    if "--write" in sys.argv[1:]:
        write()
    found = problems()
    for line in found:
        print(f"  FAIL  {line}")
    if found:
        print("\nrun: python3 .github/scripts/check_wasm_version.py --write")
        return 1
    print("  ok    the browser packages carry the crate's version")
    return 0


if __name__ == "__main__":
    sys.exit(main())
