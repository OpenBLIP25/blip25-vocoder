// Builds the two npm packages from this one crate.
//
//   @blip25/vocoder-decode   decode only            (no cargo features)
//   @blip25/vocoder          encode and decode      (--features encode)
//
// Each is a wasm-pack `--target web` build (an ES module with an explicit
// `init()`, usable with or without a bundler) plus a package.json written
// here, the package's README, and the licence and legal notices copied from
// the repository root. The npm version is the crate version in
// `wasm/Cargo.toml`, which `.github/scripts/check_wasm_version.py` holds equal
// to the root crate's.
//
//   node npm/build.mjs            # writes wasm/pkg/vocoder-decode, wasm/pkg/vocoder
//
// The script fails if the decode-only package exports an encoder or outgrows
// its size budget, so the small package cannot quietly stop being small.
import { execFileSync } from "node:child_process";
import { copyFileSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";

const WASM = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const ROOT = resolve(WASM, "..");
const REPO = "OpenBLIP25/blip25-vocoder";

// The decode-only binary is about 118 KB. The budget leaves room for ordinary
// growth and none for the encoder, which adds several hundred KB.
const DECODE_ONLY_BUDGET = 150_000;

export const PACKAGES = [
  {
    name: "@blip25/vocoder-decode",
    dir: "vocoder-decode",
    outName: "blip25_vocoder_decode",
    features: [],
    encoder: false,
    description:
      "P25 voice decoder (IMBE and AMBE+2) in WebAssembly: frames in, PCM out. Decode only, small.",
  },
  {
    name: "@blip25/vocoder",
    dir: "vocoder",
    outName: "blip25_vocoder",
    features: ["encode"],
    encoder: true,
    description:
      "P25 voice codec (IMBE and AMBE+2) in WebAssembly: encode and decode, for two-way audio in the browser.",
  },
];

const version = /^version = "([^"]+)"/m.exec(readFileSync(join(WASM, "Cargo.toml"), "utf8"))[1];

function build(pkg) {
  const out = join(WASM, "pkg", pkg.dir);
  rmSync(out, { recursive: true, force: true });
  const args = [
    "build", "--release", "--target", "web", "--no-pack",
    "--out-dir", join("pkg", pkg.dir), "--out-name", pkg.outName,
    "--", "--locked",
  ];
  if (pkg.features.length) args.push("--features", pkg.features.join(","));
  execFileSync("wasm-pack", args, { cwd: WASM, stdio: ["ignore", "ignore", "inherit"] });
  // wasm-pack drops a `*` .gitignore here, which npm would honour.
  rmSync(join(out, ".gitignore"), { force: true });

  const js = `${pkg.outName}.js`, dts = `${pkg.outName}.d.ts`;
  const bin = `${pkg.outName}_bg.wasm`, binDts = `${bin}.d.ts`;
  const manifest = {
    name: pkg.name,
    version,
    description: pkg.description,
    type: "module",
    main: js,
    module: js,
    types: dts,
    exports: {
      ".": { types: `./${dts}`, default: `./${js}` },
      [`./${bin}`]: `./${bin}`,
      "./package.json": "./package.json",
    },
    files: [js, dts, bin, binDts, "README.md", "LICENSE", "PATENT_NOTICE.md", "ATTRIBUTION.md"],
    sideEffects: false,
    license: "MIT",
    author: "Chance Lindsey",
    // Trusted publishing and provenance match this against the repository
    // that ran the workflow, case-sensitively.
    repository: { type: "git", url: `git+https://github.com/${REPO}.git`, directory: "wasm" },
    homepage: `https://github.com/${REPO}/tree/main/wasm#readme`,
    bugs: { url: `https://github.com/${REPO}/issues` },
    keywords: ["p25", "vocoder", "imbe", "ambe", "codec", "radio", "wasm", "webassembly"],
    publishConfig: { access: "public" },
  };
  writeFileSync(join(out, "package.json"), JSON.stringify(manifest, null, 2) + "\n");
  copyFileSync(join(WASM, "npm", `README.${pkg.dir}.md`), join(out, "README.md"));
  for (const f of ["LICENSE", "PATENT_NOTICE.md", "ATTRIBUTION.md"]) {
    copyFileSync(join(ROOT, f), join(out, f));
  }

  const exportsEncoder = /\bclass WasmEncoder\b/.test(readFileSync(join(out, dts), "utf8"));
  if (exportsEncoder !== pkg.encoder) {
    throw new Error(`${pkg.name}: ${exportsEncoder ? "exports" : "does not export"} WasmEncoder`);
  }
  const wasm = readFileSync(join(out, bin));
  const size = { raw: wasm.length, gzip: gzipSync(wasm, { level: 9 }).length };
  if (!pkg.encoder && size.raw > DECODE_ONLY_BUDGET) {
    throw new Error(`${pkg.name}: ${size.raw} bytes of wasm, over the ${DECODE_ONLY_BUDGET} budget`);
  }
  const glue = statSync(join(out, js)).size;
  return { out, size, glue };
}

const kb = (n) => `${(n / 1000).toFixed(1)} kB`.padStart(9);
console.log(`blip25-vocoder ${version}\n`);
console.log(`${"package".padEnd(24)} ${"wasm".padStart(9)} ${"gzipped".padStart(9)} ${"js glue".padStart(9)}`);
for (const pkg of PACKAGES) {
  const { size, glue } = build(pkg);
  console.log(`${pkg.name.padEnd(24)} ${kb(size.raw)} ${kb(size.gzip)} ${kb(glue)}   (${size.raw} / ${size.gzip} bytes)`);
}
console.log(`\nwritten to ${join(WASM, "pkg")}`);
