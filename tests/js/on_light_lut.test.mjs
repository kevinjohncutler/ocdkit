/* Node tests for onLightLut (plot/web/hdr_colormap.js): on a light backdrop the
 * colormap is reversed and its opacity follows the value, the same rule as the
 * 3D shaders' imagePixel (tests/test_raymarch_compute_wgsl.py).
 * Run: /opt/homebrew/bin/node tests/js/on_light_lut.test.mjs
 */
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const here = path.dirname(fileURLToPath(import.meta.url));
const H = require(path.join(here, "../../src/ocdkit/plot/web/hdr_colormap.js"));

let n = 0;
const test = (name, fn) => { fn(); n++; console.log("ok -", name); };

test("float LUT: color of entry N-1-i, alpha t_i * alpha_i", () => {
  const lut = H.generateImageCmapLutHdr("magma", { lift: false });
  const a = H.transparentAlpha("magma");
  for (let i = 0; i < a.length; i++) lut[4 * i + 3] = a[i];
  const out = H.onLightLut(lut);
  const N = lut.length / 4;
  assert.ok(out instanceof Float32Array);
  for (const i of [0, 1, 64, 128, 200, N - 1]) {
    const j = N - 1 - i, t = i / (N - 1);
    for (let c = 0; c < 3; c++) assert.equal(out[4 * i + c], lut[4 * j + c]);
    assert.ok(Math.abs(out[4 * i + 3] - t * a[i]) < 1e-6);
  }
  assert.equal(out[3], 0);                       // value 0: clear
});

test("uint8 LUT: reversed, alpha rounded to t * 255, input untouched", () => {
  const u8 = H.sdrLutU8("viridis");
  const copy = Uint8Array.from(u8);
  const out = H.onLightLut(u8);
  const N = u8.length / 4;
  assert.ok(out instanceof Uint8Array);
  assert.deepEqual(u8, copy);
  for (let i = 0; i < N; i++) {
    assert.equal(out[4 * i], u8[4 * (N - 1 - i)]);
    assert.equal(out[4 * i + 3], Math.round((i / (N - 1)) * 255));
  }
});

test("gray over white: 1 - v^2 (the reversed ramp at opacity v)", () => {
  const out = H.onLightLut(H.generateImageCmapLutHdr("gray", { lift: false }));
  const N = out.length / 4;
  for (const i of [0, 64, 128, 255]) {
    const v = i / (N - 1), a = out[4 * i + 3];
    // (linear values here; the check is the compositing identity, not the encoding)
    const over = out[4 * i] * a + 1 * (1 - a);
    const expect = H.generateImageCmapLutHdr("gray", { lift: false })[4 * (N - 1 - i)] * v + (1 - v);
    assert.ok(Math.abs(over - expect) < 1e-6);
  }
});

console.log(`${n} passed`);
