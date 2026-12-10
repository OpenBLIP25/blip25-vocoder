// Conformance for the WebAssembly packages.
//
// Loads the packages exactly as they will be published (the wasm-pack
// `--target web` output in wasm/pkg/) and checks every byte they produce.
//
// 1. Against the native crate, always. `tests/golden_corpus.bin` holds, for
//    every source and rate, the wire frames the native encoder produced and
//    the PCM the native decoder produced; `cargo test` asserts the native
//    crate still matches it on this commit. Here the wasm encoder must
//    produce the same wire bytes at all four rates (frame by frame, through
//    `push` in 128-sample Web Audio blocks, and through the f32 entry
//    points), and the wasm decoder the same samples.
//
// 2. Against the reference vocoder, where its capture is present.
//    `tests/dvsi_gold.bin` is not redistributable and is absent from a fresh
//    checkout; the check is skipped then, or fails if BLIP25_REQUIRE_GOLD is
//    set. It decodes the reference's own payloads and compares against the
//    reference's own audio.
//
//   node npm/build.mjs
//   node verify/verify.mjs                 # both packages in wasm/pkg/
//   node verify/verify.mjs pkg/vocoder     # or name package directories
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const WASM = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const TESTS = resolve(WASM, "..", "tests");
const FRAME = 160;

class Cursor {
  constructor(buf) { this.buf = buf; this.at = 0; }
  u16() { const v = this.buf.readUInt16LE(this.at); this.at += 2; return v; }
  u32() { const v = this.buf.readUInt32LE(this.at); this.at += 4; return v; }
  bytes(n) { const s = this.buf.subarray(this.at, this.at + n); this.at += n; return s; }
  pcm(n) {
    const raw = this.bytes(n * 2), out = new Int16Array(n);
    for (let i = 0; i < n; i++) out[i] = raw.readInt16LE(2 * i);
    return out;
  }
}

// Layout documented in tests/golden_corpus.rs. Rates are stored in rate-code
// order (0..3); decoded audio is stored for rate codes 0 and 2.
function loadCorpus() {
  const r = new Cursor(readFileSync(join(TESTS, "golden_corpus.bin")));
  if (r.bytes(8).toString("latin1") !== "B25CORP\x01") throw new Error("corpus: bad magic");
  r.bytes(r.u32());
  const sources = [];
  for (let n = r.u32(); n > 0; n--) {
    const name = r.bytes(r.u32()).toString("utf8");
    const pcm = r.pcm(r.u32() * FRAME);
    const wire = [];
    for (let rate = 0; rate < 4; rate++) {
      const frameBytes = r.u16();
      wire.push({ frameBytes, bytes: r.bytes(r.u32()) });
    }
    const decoded = [r.pcm(r.u32()), r.pcm(r.u32())];
    sources.push({ name, pcm, wire, decoded });
  }
  return sources;
}

function firstDiff(got, want) {
  if (got.length !== want.length) return `length ${got.length}, expected ${want.length}`;
  for (let i = 0; i < got.length; i++) {
    if (got[i] !== want[i]) return `first difference at ${i}: got ${got[i]}, expected ${want[i]}`;
  }
  return null;
}

function concat(chunks) {
  const out = new Uint8Array(chunks.reduce((n, c) => n + c.length, 0));
  let at = 0;
  for (const c of chunks) { out.set(c, at); at += c.length; }
  return out;
}

async function load(dir) {
  const manifest = JSON.parse(readFileSync(join(dir, "package.json"), "utf8"));
  const mod = await import(pathToFileURL(join(dir, manifest.main)).href);
  const wasmFile = manifest.files.find((f) => f.endsWith(".wasm"));
  mod.initSync({ module: readFileSync(join(dir, wasmFile)) });
  return { name: manifest.name, version: manifest.version, mod };
}

let failures = 0;
function report(label, problems, detail) {
  if (problems.length) failures++;
  console.log(`  ${problems.length ? "FAIL" : "ok  "}  ${label}  ${problems.length ? "" : detail}`);
  for (const p of problems.slice(0, 5)) console.log(`          ${p}`);
  if (problems.length > 5) console.log(`          ... and ${problems.length - 5} more`);
}

function checkDecodeAgainstNative(mod, sources) {
  const problems = [];
  let samples = 0;
  for (const s of sources) {
    [0, 2].forEach((rate, codec) => {
      const { frameBytes, bytes } = s.wire[rate];
      const dec = new mod.WasmDecoder(rate);
      const got = new Int16Array((bytes.length / frameBytes) * FRAME);
      for (let i = 0; i * frameBytes < bytes.length; i++) {
        got.set(dec.decodeFrame(bytes.subarray(i * frameBytes, (i + 1) * frameBytes)), i * FRAME);
      }
      dec.free();
      samples += got.length;
      const d = firstDiff(got, s.decoded[codec]);
      if (d) problems.push(`${s.name} rate ${rate}: ${d}`);
    });
  }
  report("decode vs native crate   ", problems, `${samples} samples, sample-exact`);
}

function checkEncodeAgainstNative(mod, sources) {
  const ways = {
    "encodeFrame": (enc, pcm) => {
      const out = [];
      for (let i = 0; i < pcm.length; i += FRAME) out.push(enc.encodeFrame(pcm.subarray(i, i + FRAME)));
      return concat(out);
    },
    "encodeFrameF32": (enc, pcm) => {
      const f32 = Float32Array.from(pcm, (v) => v / 32768);
      const out = [];
      for (let i = 0; i < f32.length; i += FRAME) out.push(enc.encodeFrameF32(f32.subarray(i, i + FRAME)));
      return concat(out);
    },
    // 128 samples is the Web Audio render quantum: never a whole frame.
    "push (128-sample blocks)": (enc, pcm) => {
      const out = [];
      for (let i = 0; i < pcm.length; i += 128) out.push(enc.push(pcm.subarray(i, i + 128)));
      if (enc.pendingSamples !== 0) throw new Error("whole frames in, samples left pending");
      return concat(out);
    },
    "pushF32 (128-sample blocks)": (enc, pcm) => {
      const f32 = Float32Array.from(pcm, (v) => v / 32768);
      const out = [];
      for (let i = 0; i < f32.length; i += 128) out.push(enc.pushF32(f32.subarray(i, i + 128)));
      return concat(out);
    },
  };
  for (const [way, run] of Object.entries(ways)) {
    const problems = [];
    let frames = 0;
    for (const s of sources) {
      for (let rate = 0; rate < 4; rate++) {
        const enc = new mod.WasmEncoder(rate);
        const got = run(enc, s.pcm);
        enc.free();
        frames += got.length / s.wire[rate].frameBytes;
        const d = firstDiff(got, s.wire[rate].bytes);
        if (d) problems.push(`${s.name} rate ${rate}: ${d}`);
      }
    }
    report(`encode vs native crate   `, problems, `${frames} frames, byte-exact, via ${way}`);
  }

  // flush() and reset(): a transmission pushed in ragged blocks and flushed
  // must equal the native one-shot `Vocoder::encode`, which the corpus does
  // not store. What can be checked here without it: after reset() the encoder
  // reproduces the corpus again, and flush() emits the padded frame plus the
  // held one.
  const problems = [];
  const s = sources[0];
  for (let rate = 0; rate < 4; rate++) {
    const { frameBytes, bytes } = s.wire[rate];
    const enc = new mod.WasmEncoder(rate);
    enc.push(s.pcm.subarray(0, 1000));
    if (enc.pendingSamples !== 1000 % FRAME) problems.push(`rate ${rate}: pendingSamples`);
    if (enc.flush().length !== 2 * frameBytes) problems.push(`rate ${rate}: flush with a partial frame is not 2 frames`);
    if (enc.flush().length !== frameBytes) problems.push(`rate ${rate}: flush with nothing pending is not 1 frame`);
    enc.reset();
    const d = firstDiff(ways["encodeFrame"](enc, s.pcm), bytes);
    if (d) problems.push(`rate ${rate} after reset(): ${d}`);
    enc.free();
  }
  report("encoder flush and reset  ", problems, "frame counts right, reset() restores power-on output");
}

// The reference capture: layout written by
// conformance/roundtrip/examples/build_dvsi_gold.rs. Both info-only wires take
// the captured payload bytes as-is: rate code 3 is the 7-octet AMBE+2 payload
// in natural / AMBE_d order, rate code 1 the 11-byte IMBE one. No reordering.
function checkDecodeAgainstReference(mod, gold) {
  const r = new Cursor(gold);
  if (r.bytes(8).toString("latin1") !== "B25GOLD\x01") throw new Error("gold: bad magic");
  r.bytes(r.u32() * FRAME * 2);
  for (let rate = 0; rate < 4; rate++) { const fb = r.u16(); r.bytes(fb * r.u32()); }
  for (const c of [{ name: "AMBE+2", rate: 3, wireBytes: 7 }, { name: "IMBE", rate: 1, wireBytes: 11 }]) {
    const want = r.pcm(r.u32());
    const pb = r.u16(), np = r.u32();
    const payloads = r.bytes(pb * np);
    const dec = new mod.WasmDecoder(c.rate);
    const got = new Int16Array(np * FRAME);
    for (let i = 0; i < np; i++) {
      got.set(dec.decodeFrame(payloads.subarray(i * pb, i * pb + c.wireBytes)), i * FRAME);
    }
    dec.free();
    const n = Math.min(got.length, want.length);
    const d = firstDiff(got.subarray(0, n), want.subarray(0, n));
    report(`decode vs reference ${c.name.padEnd(6)}`, d ? [d] : [], `${n} samples, sample-exact`);
  }
}

const dirs = process.argv.slice(2).map((d) => resolve(d));
if (!dirs.length) dirs.push(join(WASM, "pkg", "vocoder-decode"), join(WASM, "pkg", "vocoder"));
const sources = loadCorpus();
const goldPath = join(TESTS, "dvsi_gold.bin");
const gold = existsSync(goldPath) ? readFileSync(goldPath) : null;
if (!gold && process.env.BLIP25_REQUIRE_GOLD) {
  console.error(`${goldPath} is absent and BLIP25_REQUIRE_GOLD is set`);
  process.exit(1);
}

for (const dir of dirs) {
  const { name, version, mod } = await load(dir);
  console.log(`${name} ${version}`);
  checkDecodeAgainstNative(mod, sources);
  if (mod.WasmEncoder) checkEncodeAgainstNative(mod, sources);
  else console.log("  --    no encoder in this package");
  if (gold) checkDecodeAgainstReference(mod, gold);
  else console.log("  SKIP  decode vs reference: tests/dvsi_gold.bin is absent (not redistributable)");
  console.log();
}
console.log(failures ? "FAILED" : `every check passed over ${sources.length} corpus sources`);
process.exit(failures ? 1 : 0);
