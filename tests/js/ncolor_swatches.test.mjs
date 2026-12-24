/* Node tests for the N-color swatches (viewer/web/js/colormap.js): on a cyclic
 * colormap the colors are as far apart to the eye as they can be, so the last one
 * does not come close to the first, and colors added later keep away from those there are.
 * Run: node tests/js/ncolor_swatches.test.mjs
 */
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const here = path.dirname(fileURLToPath(import.meta.url));
globalThis.HdrColormap ??= require(path.join(here, "../../src/ocdkit/plot/web/hdr_colormap.js"));
require(path.join(here, "../../src/ocdkit/viewer/web/js/colormap.js"));
const C = globalThis.ViewerColormap;

let n = 0;
const test = (name, fn) => { fn(); n++; console.log("ok -", name); };

// Visible difference (OKLab distance), written out here on its own.
const lab = (c) => {
  const [r, g, b] = c.map((v) => (v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
};
const apart = (a, b) => Math.hypot(...lab(a).map((v, i) => v - lab(b)[i]));
const closest = (colors) => Math.min(...colors.flatMap((a, i) => colors.slice(0, i).map((b) => apart(a, b))));
const hue = (count) => Array.from({ length: count }, (_, i) => C.sinebowColor(i / count).slice(0, 3));

test("the first color is the one at the hue offset", () => {
  for (const at of [0, 0.35, 0.8, 1]) {
    assert.deepEqual(C.generateNColorSwatches(6, at, "sinebow")[0], C.sinebowColor(at).slice(0, 3));
  }
});

test("no two colors are close, the last and the first included", () => {
  for (const map of ["sinebow", "vivid", "pastel"]) {
    for (const at of [0, 0.35, 0.8]) {
      for (let count = 2; count <= 10; count++) {
        const c = C.generateNColorSwatches(count, at, map);
        const even = Array.from({ length: count }, (_, i) => C.getColormapColorAtT((at + i / count) % 1, map).slice(0, 3));
        assert.equal(c.length, count);
        assert.ok(closest(c) > 0.97 * closest(even), `${map} ${at} ${count}: ${closest(c)} < ${closest(even)}`);
      }
    }
  }
  // with six colors, the most that a cell colony needs, much better than at equal steps of the hue
  assert.ok(closest(C.generateNColorSwatches(6, 0, "sinebow")) > 1.6 * closest(hue(6)));
});

test("a palette that grows keeps its colors and adds distinct ones", () => {
  for (let count = 5; count <= 8; count++) {
    const base = C.generateNColorSwatches(4, 0, "sinebow");
    const grown = C.ensureNColorPaletteLength(count, base, 4, "sinebow");
    assert.equal(grown.length, count);
    assert.deepEqual(grown.slice(0, 4), base);
    assert.ok(closest(grown) > 0.6 * closest(C.generateNColorSwatches(count, 0, "sinebow")), `${count}: ${closest(grown)}`);
  }
});

test("a colormap that is not cyclic is spanned from end to end", () => {
  const c = C.generateNColorSwatches(5, 0, "viridis");
  assert.deepEqual(c[0], C.getColormapColorAtT(0, "viridis").slice(0, 3));
  assert.deepEqual(c[4], C.getColormapColorAtT(1, "viridis").slice(0, 3));
});

console.log(`${n} tests passed`);
