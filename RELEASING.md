# Releasing

This repository publishes one crate, `blip25-vocoder`.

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

## What ships

The `include` list in `Cargo.toml` is an allowlist. It ships the library
source, the three examples, the benchmark, every test that runs without
external material (with `tests/golden_corpus.bin`), `LICENSE`, `README.md`,
`CHANGELOG.md`, `PATENT_NOTICE.md` and `ATTRIBUTION.md`.

It does not ship:

- `tests/dvsi_gold.rs`, whose fixture is a capture of the reference vocoder and
  cannot be redistributed. Neither that fixture nor `tests/engine_golden.bin`
  is in the repository.
- `conformance/`, `fuzz/` and `wasm/`.
- `DESIGN.md`, `INTEGRATION.md` and `docs/`. The README links to them on
  GitHub.

## Release steps

1. **Pick the version.** Patch and minor releases must be backward compatible.
   The `semver` CI job compares against the last published release and fails if
   the bump is too small.

2. **Bump `version` under `[workspace.package]`** in the root `Cargo.toml`. It
   is the only place the version is written.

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

   `.github/workflows/publish.yml` runs on `v*` tags. It checks that the tag
   matches the crate version, runs the tests and publishes.

8. **Confirm the upload.** Check that docs.rs built the release. It builds with
   all features, so a documentation error behind a feature can fail there after
   a clean publish. Fixing that needs a new patch version.

## If a publish fails

A failed `cargo publish` leaves nothing on the registry, so the version number
is still free. Fix the problem, delete and re-push the tag
(`git push --delete origin vX.Y.Z`), and let the workflow run again.

Once the upload succeeds the version is immutable. A correction is a new
version, and the bad one is yanked.
