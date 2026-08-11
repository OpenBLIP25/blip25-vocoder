#!/usr/bin/env python3
"""Pre-flight checks for a crates.io release.

`blip25-vocoder` is the only publishable crate in this workspace; the
conformance members carry `publish = false`. Its `Cargo.toml` lists `include`
file by file rather than globbing, because the reference-vocoder captures under
`tests/` are not ours to redistribute and several examples hard-code paths to a
corpus nobody else has. A hand-maintained include list is exactly the kind of
thing that goes stale silently: the mistake does not degrade the published
crate, it stops it compiling, and it is only visible after an upload that
cannot be taken back.

What this checks, none of which needs the registry:

  1. exactly one publishable crate, and it is `blip25-vocoder`
  2. `cargo package --list` succeeds (manifest parses, include globs resolve)
  3. every path dependency declares a version
  4. every packaged .rs file's include_bytes!/include_str! targets are packaged
  5. the crate ships LICENSE and README.md

Run: python3 .github/scripts/check_publishable.py
"""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CRATE = "blip25-vocoder"
failures: list[str] = []


def fail(msg: str) -> None:
    failures.append(msg)
    print(f"  FAIL  {msg}")


def ok(msg: str) -> None:
    print(f"  ok    {msg}")


def cargo_metadata() -> dict:
    out = subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--no-deps"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    return json.loads(out.stdout)


def package_list(name: str) -> list[str] | None:
    r = subprocess.run(
        ["cargo", "package", "-p", name, "--allow-dirty", "--no-verify", "--list"],
        cwd=ROOT, capture_output=True, text=True,
    )
    if r.returncode != 0:
        fail(f"{name}: `cargo package --list` failed:\n{r.stderr.strip()[:400]}")
        return None
    return r.stdout.split()


def main() -> int:
    meta = cargo_metadata()
    # cargo reports publish=None for "publishable anywhere", publish=[] for
    # `publish = false`, or a list of allowed registries.
    publishable = [p for p in meta["packages"] if p.get("publish") is None]
    names = sorted(p["name"] for p in publishable)

    print("[1/5] the workspace publishes exactly one crate")
    if names == [CRATE]:
        ok(f"{CRATE} is the only publishable crate")
    else:
        fail(f"expected [{CRATE}] to be publishable, found {names} — a new "
             f"member needs `publish = false`, or this script needs updating")
        return 1

    pkg = publishable[0]
    crate_dir = Path(pkg["manifest_path"]).parent
    print(f"\npublishing {CRATE} {pkg['version']}\n")

    print("[2/5] `cargo package --list` succeeds")
    listed = package_list(CRATE)
    if listed is None:
        print(f"\n{len(failures)} publishability problem(s) found")
        return 1
    ok(f"manifest parses, include globs resolve, {len(listed)} file(s) packaged")

    print("\n[3/5] path dependencies declare a version")
    path_deps = [d for d in pkg["dependencies"] if d.get("path")]
    if not path_deps:
        ok("no path dependencies")
    for d in path_deps:
        if d["req"] == "*":
            fail(f"{CRATE} -> {d['name']}: path dep has no version; "
                 f"`cargo publish` will reject this")
        else:
            ok(f"{CRATE} -> {d['name']} = {d['req']}")

    print("\n[4/5] every packaged file's compile-time includes are packaged too")
    # `include_bytes!` / `include_str!` resolve at compile time, so a shipped
    # source file whose fixture was left out does not degrade — it fails to
    # compile the crate.
    include_re = re.compile(r'include_(?:bytes|str)!\s*\(\s*"([^"]+)"\s*\)')
    shipped_sources = [f for f in listed if f.endswith(".rs")]
    missing = []
    for rel in shipped_sources:
        src_path = crate_dir / rel
        if not src_path.exists():
            continue
        for target in include_re.findall(src_path.read_text(encoding="utf8")):
            # Paths in the macro are relative to the including file.
            resolved = (src_path.parent / target).resolve()
            try:
                want = resolved.relative_to(crate_dir.resolve()).as_posix()
            except ValueError:
                # Outside the crate root; cargo cannot package it at all.
                missing.append(f"{rel} -> {target} (outside the crate)")
                continue
            if want not in listed:
                missing.append(f"{rel} -> {want}")
    if missing:
        for m in missing:
            fail(f"{m} is included at compile time but not packaged — the "
                 f"published crate will not compile")
    else:
        ok(f"{len(shipped_sources)} shipped source file(s), all compile-time "
           f"includes present")

    print("\n[5/5] the crate ships its license and readme")
    # PATENT_NOTICE.md and ATTRIBUTION.md live at the repository root only — the
    # crate description points readers there rather than into the tarball.
    for n in ("LICENSE", "README.md"):
        if n not in listed:
            fail(f"{n} is not in the package — the published crate must carry it")
        elif not (crate_dir / n).exists():
            fail(f"{n} is listed in `include` but does not exist")
        else:
            ok(f"{n} shipped")

    print()
    if failures:
        print(f"{len(failures)} publishability problem(s) found")
        return 1
    print("all publishability checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
