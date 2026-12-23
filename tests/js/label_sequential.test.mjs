/* Node tests for the label palette (viewer/web/js/colormap.js): sequential mode
 * spreads the labels the image holds over the whole colormap in label order, and
 * no cell label lands on palette entry 0 (the background).
 * Run: /opt/homebrew/bin/node tests/js/label_sequential.test.mjs
 */
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const here = path.dirname(fileURLToPath(import.meta.url));
globalThis.HdrColormap = require(path.join(here, "../../src/ocdkit/plot/web/hdr_colormap.js"));
require(path.join(here, "../../src/ocdkit/viewer/web/js/colormap.js"));
const C = globalThis.ViewerColormap;
const N = C.PALETTE_TEXTURE_SIZE;

let n = 0;
const test = (name, fn) => { fn(); n++; console.log("ok -", name); };
const range = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i);
const frac = (l, labels, cyclic = true, offset = 0) =>
  C.getLabelColorFraction(l, false, 0, cyclic, offset, labels);

test("labels 0, N, 2N, ... never use the background entry", () => {
  assert.equal(C.paletteIndex(0), 0);
  for (const l of [1, 1023, 1024, 1025, 2046, 2047, 5000]) {
    const e = C.paletteIndex(l);
    assert.ok(e >= 1 && e <= N - 1, `label ${l} -> entry ${e}`);
    assert.equal(e, 1 + ((l - 1) % (N - 1)));
  }
  assert.equal(C.paletteIndex(1024), 1);
});

test("cyclic: 20 labels sit evenly around the whole cycle", () => {
  const labels = range(1, 20);
  const t = labels.map((l) => frac(l, labels));
  for (let i = 0; i < 20; i++) assert.ok(Math.abs(t[i] - i / 20) < 1e-12);
  // the spread does not depend on the label numbers, only on their order
  const sparse = [3, 10, 11, 400, 900];
  assert.deepEqual(sparse.map((l) => +frac(l, sparse).toFixed(9)), [0, 0.2, 0.4, 0.6, 0.8]);
});

test("cyclic: the hue offset rotates the spread", () => {
  const labels = range(1, 4);
  assert.deepEqual(labels.map((l) => frac(l, labels, true, 0.1)).map((x) => +x.toFixed(6)),
    [0.1, 0.35, 0.6, 0.85]);
});

test("non-cyclic: the first label is one end of the colormap, the last the other", () => {
  const labels = range(1, 20);
  assert.equal(frac(1, labels, false), 0);
  assert.equal(frac(20, labels, false), 1);
  assert.equal(frac(1, [7], false), 0);           // a single label
});

test("without a label list, every run of N-1 labels spans the colormap once", () => {
  assert.equal(frac(1, null), 0);
  assert.ok(Math.abs(frac(512, null) - 511 / 1023) < 1e-12);
  assert.equal(frac(1024, null), frac(1, null));
  // labels past the palette alias, so the list is not used
  assert.equal(frac(2000, [5, 2000]), frac(2000, null));
});

test("the palette texture holds the same colors as getColormapColor", () => {
  const labels = [2, 5, 9, 14];
  for (const shuffle of [false, true]) {
    for (const colormap of ["sinebow", "viridis"]) {
      const data = C.buildPaletteTextureData({ nColorActive: false, colormap, shuffle, seed: 3,
        hueOffset: 0.2, labels });
      for (const l of [...labels, 1030]) {
        const rgb = C.getColormapColor(l, colormap, shuffle, 3, 0.2, labels);
        const e = C.paletteIndex(l);
        assert.deepEqual([data[4 * e], data[4 * e + 1], data[4 * e + 2]], rgb.slice(0, 3).map((v) => Math.round(v)),
          `${colormap} shuffle=${shuffle} label ${l}`);
      }
    }
  }
});

test("sinebow: a few labels are far apart in hue (the whole cycle, not a slice of it)", () => {
  const labels = range(1, 6);
  const data = C.buildPaletteTextureData({ nColorActive: false, colormap: "sinebow", shuffle: false,
    seed: 0, hueOffset: 0, labels });
  const hue = (e) => {
    const [r, g, b] = [data[4 * e], data[4 * e + 1], data[4 * e + 2]].map((v) => v / 255);
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b), d = mx - mn;
    if (!d) return 0;
    const h = mx === r ? ((g - b) / d) % 6 : mx === g ? (b - r) / d + 2 : (r - g) / d + 4;
    return ((h * 60) + 360) % 360;
  };
  const hs = labels.map(hue);
  for (let i = 1; i < hs.length; i++) {
    const gap = Math.abs(hs[i] - hs[i - 1]);
    assert.ok(Math.min(gap, 360 - gap) > 40, `labels ${i} and ${i + 1}: ${hs[i - 1]} vs ${hs[i]}`);
  }
});

const shuf = (l, labels, seed = 0, cyclic = true) =>
  C.getLabelColorFraction(l, true, seed, cyclic, 0, labels);

test("shuffled: the same evenly spaced colors as sequential, in another order", () => {
  for (const labels of [range(1, 6), range(1, 20), [3, 10, 11, 400, 900]]) {
    for (const seed of [0, 1, 7]) {
      for (const cyclic of [true, false]) {
        const a = labels.map((l) => frac(l, labels, cyclic)).sort((x, y) => x - y);
        const b = labels.map((l) => shuf(l, labels, seed, cyclic)).sort((x, y) => x - y);
        assert.deepEqual(b.map((x) => +x.toFixed(9)), a.map((x) => +x.toFixed(9)));
      }
    }
  }
});

test("shuffled: the seed reorders the colors", () => {
  const labels = range(1, 12);
  const orders = [0, 1, 2, 3].map((seed) => labels.map((l) => shuf(l, labels, seed)).join());
  assert.equal(new Set(orders).size, orders.length);
  assert.notEqual(orders[0], labels.map((l) => frac(l, labels)).join());
});

test("shuffled: a new label moves the others by at most one place", () => {
  const labels = range(1, 30);
  const more = range(1, 31);
  for (const l of labels) {
    const p0 = Math.round(shuf(l, labels, 5) * labels.length);
    const p1 = Math.round(shuf(l, more, 5) * more.length);
    assert.ok(p1 - p0 === 0 || p1 - p0 === 1, `label ${l}: place ${p0} -> ${p1}`);
  }
});

console.log(`${n} passed`);
