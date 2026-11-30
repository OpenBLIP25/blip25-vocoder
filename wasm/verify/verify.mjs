// Conformance for the WebAssembly build.
//
// Decodes the reference vocoder's own payloads through the wasm binary and
// compares, sample for sample, against the reference's own decoded audio. Both
// come from the fixture `tests/dvsi_gold.bin`, which is git-ignored and has to
// be built locally (see conformance/roundtrip/examples/build_dvsi_gold.rs).
// With the fixture present this needs no emulator and no reference binary.
//
// This is the same artifact the browser loads, so passing here means the
// browser decodes bit-exactly.
//
//   wasm-pack build --release --target nodejs --out-dir /tmp/pkg-node
//   node verify/verify.mjs /tmp/pkg-node ../tests/dvsi_gold.bin
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const wasm = require(process.argv[2] + "/blip25_wasm_decoder.js");

const buf = readFileSync(process.argv[3]);
if (buf.subarray(0, 8).toString("latin1") !== "B25GOLD\x01") throw new Error("bad magic");
let at = 8;
const u16 = () => { const v = buf.readUInt16LE(at); at += 2; return v; };
const u32 = () => { const v = buf.readUInt32LE(at); at += 4; return v; };
const take = (n) => { const s = buf.subarray(at, at + n); at += n; return s; };

const nFrames = u32();
take(nFrames * 160 * 2);                       // input PCM, not needed here
for (let r = 0; r < 4; r++) { const fb = u16(), nw = u32(); take(fb * nw); }

// Both info-only wires take the captured payload bytes as-is: rate code 3 is
// the 7-octet AMBE+2 payload in natural / AMBE_d order, rate code 1 the 11-byte
// IMBE one. No reordering: permuting the AMBE+2 bytes into the reference
// chip's r34 column interleave before feeding them scrambles every parameter
// in the frame.
let failures = 0;
for (const c of [
  { name: "AMBE+2", rateCode: 3, toWire: (f) => f.subarray(0, 7) },
  { name: "IMBE",   rateCode: 1, toWire: (f) => f.subarray(0, 11) },
]) {
  const nPcm = u32();
  const rawPcm = take(nPcm * 2);
  const want = new Int16Array(nPcm);
  for (let i = 0; i < nPcm; i++) want[i] = rawPcm.readInt16LE(2 * i);
  const pb = u16(), np = u32();
  const payloads = take(pb * np);

  const dec = new wasm.WasmDecoder(c.rateCode);
  const got = new Int16Array(np * 160);
  for (let i = 0; i < np; i++) {
    got.set(dec.decodeFrame(c.toWire(payloads.subarray(i * pb, (i + 1) * pb))), i * 160);
  }
  const n = Math.min(got.length, want.length);
  let bad = 0, first = -1;
  for (let i = 0; i < n; i++) if (got[i] !== want[i]) { bad++; if (first < 0) first = i; }
  if (bad) failures++;
  console.log(`  ${c.name.padEnd(7)} ${n} samples  ${bad ? `MISMATCH ${bad}, first at ${first}` : "sample-exact vs the reference"}`);
}
console.log(failures ? "\nFAILED" : "\nwasm decode is bit-exact with the reference, in both codecs");
process.exit(failures ? 1 : 0);
