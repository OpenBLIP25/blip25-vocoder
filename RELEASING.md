# Releasing

This repository publishes three things from one tag:

- the crate `blip25-vocoder` to crates.io;
- its Python bindings in `python/` to PyPI, also as `blip25-vocoder`;
- its WebAssembly build in `wasm/` to npm, as `@blip25/vocoder` (encode and
  decode) and `@blip25/vocoder-decode` (decode only).

They always carry the same version. The wheel and the npm packages are built
from the crate source in this checkout, not from crates.io.

> **Publishing is irreversible.** A version can be yanked but never deleted, and
> a crate name can never be reclaimed. This crate ships a patent-encumbered,
> reverse-engineered codec — re-read [`PATENT_NOTICE.md`](./PATENT_NOTICE.md)
> and [`ATTRIBUTION.md`](./ATTRIBUTION.md) before any upload under a new crate
> name.

## One-time setup

1. A crates.io API token in the repository secrets as `CARGO_REGISTRY_TOKEN`
   (Settings → Secrets and variables → Actions).
2. The first publish of a crate name needs a token with the **publish-new**
   scope. After that, publish-update is enough.
3. A PyPI trusted publisher for the `blip25-vocoder` project (PyPI → the
   project → Settings → Publishing) naming owner `OpenBLIP25`, repository
   `blip25-vocoder` and workflow `wheels.yml`. No PyPI token is stored. The
   entry is matched on all three, so renaming the workflow file breaks the
   upload until the entry is changed.
4. An npm trusted publisher on **each** of `@blip25/vocoder` and
   `@blip25/vocoder-decode` (npmjs.com → the package → Settings → Trusted
   publishing → GitHub Actions): organization or user `OpenBLIP25`, repository
   `blip25-vocoder`, workflow filename `npm.yml`, no environment, `npm publish`
   allowed. Every field is case-sensitive and npm does not check them when
   they are saved; a mistake shows up as a failed publish. No npm token is
   stored. The `blip25` organization on npm owns the scope, and the npm
   account that manages it must have two-factor authentication on.

### The first npm release

npm attaches a trusted publisher only to a package that already exists, so
step 4 cannot be done before the first release. That one release publishes
with a token instead:

1. Before the tag: a granular access token, read and write, limited to the
   `@blip25` scope, allowed to bypass 2FA, expiring in 7 days, stored as the
   repository secret `NPM_TOKEN`. When that secret is set, `npm.yml` publishes
   with it (and still attaches provenance); when it is absent, `npm.yml` uses
   trusted publishing.
2. After both packages are on npm: delete the secret and revoke the token.
3. Just before the *second* release tag: add the two trusted-publisher
   entries of step 4. A new entry expires unless a publish uses it within
   2 days, so adding them earlier wastes them.
4. After the second release succeeds: on each package, Settings → Publishing
   access → "Require two-factor authentication and disallow tokens".

## What ships

The `include` list in `Cargo.toml` is an allowlist. It ships the library
source, the three examples, the benchmark, every test that runs without
external material (with `tests/golden_corpus.bin`), `LICENSE`, `README.md`,
`CHANGELOG.md`, `PATENT_NOTICE.md` and `ATTRIBUTION.md`.

It does not ship:

- `tests/dvsi_gold.rs`, whose fixture is a capture of the reference vocoder and
  cannot be redistributed. Neither that fixture nor `tests/engine_golden.bin`
  is in the repository.
- `conformance/`, `fuzz/`, `wasm/` and `python/`.
- `DESIGN.md`, `INTEGRATION.md` and `docs/`. The README links to them on
  GitHub.

The Python source distribution is assembled by maturin from `python/` plus a
copy of the crate, and that copy follows the same `include` list. Nothing the
crate withholds reaches PyPI.

Each npm package is assembled by `wasm/npm/build.mjs` and holds only the
compiled module, its JavaScript glue and TypeScript types, a README from
`wasm/npm/`, and `LICENSE`, `PATENT_NOTICE.md` and `ATTRIBUTION.md` copied from
the repository root at build time. No source and no fixture is in it. CI and
`npm.yml` both fail if the licence or the patent notice in a tarball differs
from the root file.

## Release steps

1. **Pick the version.** Patch and minor releases must be backward compatible.
   The `semver` CI job compares against the last published release and fails if
   the bump is too small.

2. **Bump `version` under `[workspace.package]`** in the root `Cargo.toml`,
   then carry it into the Python bindings:

   ```bash
   python3 .github/scripts/check_python_version.py --write
   ```

   `python/` is its own Cargo workspace and cannot inherit the version, so the
   script writes it into `python/Cargo.toml` and `python/Cargo.lock`. CI fails
   if they disagree with the root. If the release adds or renames public API,
   decide here whether the bindings expose it: `python/src/lib.rs`, the `.pyi`
   stubs and `python/README.md`.

   `wasm/` is a separate workspace too, and its version is the version the
   npm packages are published at:

   ```bash
   python3 .github/scripts/check_wasm_version.py --write
   ```

   That writes `wasm/Cargo.toml` and `wasm/Cargo.lock`; CI fails if they
   disagree with the root. As with Python, decide here whether new public API
   belongs in the browser packages: `wasm/src/`, `wasm/README.md` and the two
   package READMEs in `wasm/npm/`.

   `fuzz/` is a third workspace whose lockfile records the crate's version.
   CI builds it with `--locked`, so update it:

   ```bash
   cargo update --manifest-path fuzz/Cargo.toml -p blip25-vocoder
   ```

3. **Update `CHANGELOG.md`.** Move the `[Unreleased]` entries into a new
   `## [X.Y.Z] - YYYY-MM-DD` section and update the links at the bottom. If the
   release changes codec output, provenance or the legal position, say so at
   the top of the section.

4. **Run the reference comparison. This step is mandatory and CI cannot do
   it.** The captures of the reference vocoder are not redistributable, so CI
   skips every test that compares against them. On a machine that has
   `tests/dvsi_gold.bin` and `tests/engine_golden.bin`:

   ```bash
   BLIP25_REQUIRE_GOLD=1 cargo test --workspace --release --all-features
   ```

   With the variable set, a missing capture fails where it would otherwise
   skip. Do not release if this has not passed on the release commit. It is the
   only check that the codec is still correct; the tests CI runs show only that
   its output has not changed.

5. **Run the remaining checks locally.** CI runs all of these, but the publish
   cannot be undone:

   ```bash
   cargo test --workspace --release
   cargo test -p blip25-vocoder --no-default-features --release
   RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p blip25-vocoder --all-features
   cargo deny check advisories bans licenses sources
   cargo +1.85 build -p blip25-vocoder --all-features    # declared MSRV
   python3 .github/scripts/check_publishable.py
   cargo package -p blip25-vocoder
   ```

   And for the bindings, in a virtualenv with `maturin`, `pytest` and `numpy`:

   ```bash
   python3 .github/scripts/check_python_version.py
   cargo clippy --manifest-path python/Cargo.toml --locked --all-targets -- -D warnings
   pip install ./python && python -m pytest python/tests -q
   ```

   And for the browser packages, with `wasm-pack` 0.15 and Node 22 or later.
   Run this on the machine that has `tests/dvsi_gold.bin`, so the decoder is
   compared against the reference as well as against the native crate:

   ```bash
   python3 .github/scripts/check_wasm_version.py
   node wasm/npm/build.mjs
   BLIP25_REQUIRE_GOLD=1 node wasm/verify/verify.mjs
   ```

   If the sizes `build.mjs` prints have moved, update them in `README.md`,
   `wasm/README.md` and `wasm/npm/README.*.md`.

   `cargo package` assembles the tarball from the `include` list and builds it
   in `target/package/` with nothing else from the repository present, so a
   file that `include` omits fails here and not after upload.
   `check_publishable.py` checks what that build does not: that the workspace
   publishes exactly one crate, that every file a packaged source pulls in at
   compile time is packaged, and that the licence, changelog and legal notices
   ship.

6. **Commit to `main`** and wait for CI.

7. **Tag and push.**

   ```bash
   git tag -a vX.Y.Z -m "blip25-vocoder X.Y.Z"
   git push origin vX.Y.Z
   ```

   Three workflows run on `v*` tags. `publish.yml` checks that the tag matches
   the crate version, runs the tests, publishes to crates.io and then creates
   the GitHub Release page, with the version's `CHANGELOG.md` section as its
   notes. `wheels.yml`
   checks the tag against the bindings' version, builds a wheel per platform
   and an sdist, and publishes to PyPI. `npm.yml` checks the tag against the
   browser packages' version, builds both packages, verifies them byte for
   byte against the native crate, and publishes each to npm. None waits for
   another.

8. **Confirm the upload.** Check that docs.rs built the release. It builds with
   all features, so a documentation error behind a feature can fail there after
   a clean publish. Fixing that needs a new patch version. Check that the
   PyPI release lists three wheels and the sdist. Check that both npm packages
   show the new version, and that each shows a provenance badge naming this
   repository and `npm.yml`. Check that the repository's Releases page shows
   the new version as Latest.

## If a publish fails

A failed `cargo publish` leaves nothing on the registry, so the version number
is still free. Fix the problem, delete and re-push the tag
(`git push --delete origin vX.Y.Z`), and let the workflow run again.

The uploads are independent, so one can succeed while another fails. If
the failure needs no new commit, re-run the failed workflow from the Actions
tab and leave the tag alone. If it needs a fix, re-pushing the tag also re-runs
the workflows that already succeeded. `publish.yml` sees the version on
crates.io, skips the upload and passes; `wheels.yml` and `npm.yml` fail at
their upload step because the version exists, which is harmless. The same
holds for PyPI and npm: a failed upload leaves the version free, a successful
one is permanent.

The GitHub Release page is created only after the crate is published, and is
left alone if it already exists. To redo its notes, edit the page or delete it
and re-run the `GitHub Release` job.

`npm.yml` publishes the two packages in separate jobs. If one fails, use
"Re-run failed jobs": it retries that package alone, with the tarball the
build job already verified.

Once the upload succeeds the version is immutable. A correction is a new
version, and the bad one is yanked.
