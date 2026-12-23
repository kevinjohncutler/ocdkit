/* Node tests for the color map table: the viewer (viewer/web/js/colormap.js) and
 * the HDR colors of figures and the 3D view read the one in plot/web/hdr_colormap.js.
 * The files are loaded as the page loads them, one after the other into one window.
 * Run: node tests/js/colormap_table.test.mjs
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const src = path.join(path.dirname(fileURLToPath(import.meta.url)), "../../src/ocdkit");
const page = vm.createContext({ console });
page.window = page.self = page;
for (const file of ["plot/web/hdr_colormap.js", "viewer/web/js/colormap.js"])
  vm.runInContext(fs.readFileSync(path.join(src, file), "utf8"), page, { filename: file });
const { HdrColormap: H, ViewerColormap: V } = page;

let n = 0;
const test = (name, fn) => { fn(); n++; console.log("ok -", name); };
const at = (lut, i) => Array.from(lut.slice(4 * i, 4 * i + 3));
const near = (got, want, by, what) => got.forEach((v, i) =>
  assert.ok(Math.abs(v - want[i]) <= by, `${what}: ${got} is not ${want}`));

// Looked up in the Python maps at the positions i / 255.
const PYTHON = {
  viridis: { 0: [68, 1, 84], 128: [33, 145, 140], 255: [253, 231, 37] },
  magma: { 40: [41, 17, 90], 128: [183, 55, 121], 235: [254, 216, 154] },
  plasma: { 0: [13, 8, 135], 128: [204, 71, 120], 255: [240, 249, 33] },
  inferno: { 40: [47, 10, 91], 128: [188, 55, 84], 235: [244, 225, 86] },
  cividis: { 20: [0, 48, 112], 128: [125, 124, 120], 235: [234, 211, 76] },
  turbo: { 0: [48, 18, 59], 128: [164, 252, 60], 255: [122, 4, 3] },
  gist_ncar: { 40: [0, 184, 255], 128: [219, 255, 32], 204: [241, 7, 255] },
  hot: { 40: [116, 0, 0], 128: [255, 92, 0], 235: [255, 255, 176] },
};

test("the 2D view shows the Python colors", () => {
  for (const [name, colors] of Object.entries(PYTHON))
    for (const [i, rgb] of Object.entries(colors))
      near(at(V.generateImageCmapLut(name), +i), rgb, 3, `${name} at ${i}`);
});

test("every map in the menus is computed or in the table", () => {
  const computed = ["gray", "gray-clip", "sinebow", "vivid", "pastel"];
  for (const { value } of [...V.IMAGE_COLORMAPS, ...V.LABEL_COLORMAPS])
    assert.ok(computed.includes(value) || H.COLORMAP_STOPS[value], value);
});

test("figures and the 3D view shape their light from the same colors", () => {
  const toLight = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
  const lum = (rgb) => 0.2126 * toLight(rgb[0] / 255) + 0.7152 * toLight(rgb[1] / 255) + 0.0722 * toLight(rgb[2] / 255);
  for (const name of Object.keys(PYTHON)) {
    const plain = V.generateImageCmapLut(name);
    const light = H.generateImageCmapLutHdr(name, { lift: false });       // linear Display P3
    for (let i = 0; i < 256; i += 15) {
      const [r, g, b] = at(light, i);
      const y = 0.2289746 * r + 0.6917385 * g + 0.0792869 * b;
      assert.ok(Math.abs(y - lum(at(plain, i))) < 0.01, `${name} at ${i}`);
    }
  }
});

console.log(`${n} tests passed`);
