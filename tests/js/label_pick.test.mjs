/* Node tests for labelAt in both label renderers (plot/web/label_gl.js and
 * label_gpu.js): the label under the pointer is the label of the pixel it is over.
 * Run: node tests/js/label_pick.test.mjs
 */
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const web = path.join(path.dirname(fileURLToPath(import.meta.url)), "../../src/ocdkit/plot/web");
const GL = require(path.join(web, "label_gl.js"));
const GPU = require(path.join(web, "label_gpu.js"));

let n = 0;
const test = (name, fn) => { fn(); n++; console.log("ok -", name); };

const w = 6, h = 3;
const labels = Int32Array.from([1, 1, 1, 2, 3, 3,
                                4, 4, 5, 5, 0, 6,
                                7, 7, 7, 8, 8, 9]);

for (const [name, Renderer] of [["WebGL", GL.LabelGLRenderer], ["WebGPU", GPU.LabelGPURenderer]]) {
  // The lookup needs only the labels and their size, so no canvas is made.
  const at = (x, y, state = { labels, w, h }) => Renderer.prototype.labelAt.call(state, x, y);

  test(`${name}: every position over a pixel gives the label of that pixel`, () => {
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (const d of [0, 0.3, 0.5, 0.7, 0.99]) {
      assert.equal(at(x + d, y + d), labels[y * w + x], `position ${x + d}, ${y + d}`);
    }
  });
  test(`${name}: the far edges belong to the last pixel`, () => {
    assert.equal(at(w, 0), 3);
    assert.equal(at(0, h), 7);
    assert.equal(at(w, h), 9);
  });
  test(`${name}: nothing outside the image, or without labels`, () => {
    for (const [x, y] of [[-0.01, 0], [0, -0.01], [w + 0.01, 0], [0, h + 0.01], [NaN, 0]]) {
      assert.equal(at(x, y), 0, `position ${x}, ${y}`);
    }
    assert.equal(at(0, 0, { labels: null, w, h }), 0);
  });
}

test("the pointer maps to the pixel it is over, up to the border of the canvas", () => {
  const cssW = 600, cssH = 300, state = { s: 1, tx: 0, ty: 0 };
  for (let cx = 0; cx <= cssW; cx += 5) {
    const p = GL.imagePointFromCss(state, w, h, cssW, cssH, cx, 50);
    const want = labels[Math.min(Math.floor(cx / 100), w - 1)];
    assert.equal(GL.LabelGLRenderer.prototype.labelAt.call({ labels, w, h }, p.px, p.py), want, `at ${cx}`);
  }
});

console.log(`\nALL ${n} label pick tests passed`);
