/* Node tests for the half-precision conversions of the 3D view (volume3d-gpu.js and
 * volume3d.js), which must not depend on what the browser offers for them.
 * Run: node tests/js/half_float.test.mjs
 */
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { decodeHalf, encodeHalf } from "./half_float.mjs";

const require = createRequire(import.meta.url);
const js = path.join(path.dirname(fileURLToPath(import.meta.url)), "../../src/ocdkit/viewer/web/js");
const { _toF16, _halfTable } = require(path.join(js, "volume3d-gpu.js"));
const V = require(path.join(js, "volume3d.js"));

let n = 0;
const test = (name, fn) => { fn(); n++; console.log("ok -", name); };
const ALL = Uint16Array.from({ length: 65536 }, (_, h) => h);
const same = (got, want, what) => {
  assert.equal(got.length, want.length);
  for (let i = 0; i < want.length; i++) assert.ok(Object.is(got[i], want[i]), `${what(i)}: ${got[i]}, not ${want[i]}`);
};

test("every half is decoded exactly", () => {
  const want = Float32Array.from(ALL, decodeHalf), hex = (h) => "0x" + h.toString(16);
  same(_halfTable(), want, hex);
  same(Float32Array.from(ALL, V._halfToFloat), want, hex);
  same(V.bytesToTyped(new Uint8Array(ALL.buffer), "float16", [65536]).data, want, hex);
});

test("a float becomes the nearest half", () => {
  const f = new Float32Array(1), u = new Uint32Array(f.buffer), src = [NaN, Infinity, 1e10, 1e-10, 2 ** -149];
  const next = (x, by) => { f[0] = x; u[0] += by; return f[0]; };
  for (let h = 0; h < 0x7c00; h++) {             // each half, the middle to the next one, and the floats beside both
    const x = decodeHalf(h), middle = (x + (h < 0x7bff ? decodeHalf(h + 1) : 65536)) / 2;
    src.push(x, next(x, 1), next(middle, -1), middle, next(middle, 1));
  }
  const both = Float32Array.from([...src, ...src.map((x) => -x)]);
  same(_toF16(both), Uint16Array.from(both, encodeHalf), (i) => both[i]);
});

console.log(`${n} passed`);
