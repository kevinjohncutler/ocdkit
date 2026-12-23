/* Node test for VolumeGPU.setWindow: the 2D histogram bounds (positions on its
 * 0..255 axis, which spans the data's min..max) map onto the normalized 3D
 * texture at full precision.
 * Run: /opt/homebrew/bin/node tests/js/window.test.mjs
 */
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const here = path.dirname(fileURLToPath(import.meta.url));
const { VolumeGPU } = require(path.join(here, "../../src/ocdkit/viewer/web/js/volume3d-gpu.js"));

let n = 0;
const test = (name, fn) => { fn(); n++; console.log("ok -", name); };
const fake = (valueRange) => Object.assign(Object.create(VolumeGPU.prototype), {
  valueRange, renders: 0, exposures: 0, _requestRender() { this.renders++; }, _scheduleExposure() { this.exposures++; } });
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} != ${b}`);

test("the depth cue's data box is the bricks above the window's low end", () => {
  // 40 x 36 x 20 voxels -> 3 x 3 x 2 bricks of 16; only brick (x=1, y=2, z=0) holds values above 0.5
  const NX = 40, NY = 36, NZ = 20, bm = new Float32Array(3 * 3 * 2).fill(0.2);
  bm[(0 * 3 + 2) * 3 + 1] = 0.9;
  const g = Object.assign(fake([0, 255]), { NX, NY, NZ, size: [NX, NY, NZ], step: [1, 1, 1], scale: [1, 1, 2], _brickMaxHost: bm });
  VolumeGPU.prototype.setWindow.call(g, 0.5 * 255, 255);
  // world = box min + voxel index (z scaled); the last bricks are clipped to the volume
  assert.deepEqual(g._cueBox.min, [-20 + 16, -18 + 32, -20 + 0]);
  assert.deepEqual(g._cueBox.max, [-20 + 32, -18 + 36, -20 + 16 * 2]);
  VolumeGPU.prototype.setWindow.call(g, 0.95 * 255, 255);   // nothing above the low end: whole volume
  assert.equal(g._cueBox, null);
});

test("a new z step stretches the depth cue's box with the volume, and keeps the view of it", () => {
  const g = Object.assign(fake([0, 255]), { NX: 40, NY: 36, NZ: 20, size: [40, 36, 20], step: [1, 1, 1], scale: [1, 1, 1],
    _brickMaxHost: new Float32Array(3 * 3 * 2).fill(1), target: [3, 2, 4], radius: 90, _home: { target: [0, 0, 0], radius: 100 } });
  g.setWindow(0, 255);
  const { diag } = g._box(), exposures = g.exposures;
  g.setZScale(5);
  const box = g._box();
  assert.deepEqual([box.min[2], box.max[2]], [-50, 50]);
  assert.deepEqual(g._cueBox, { min: box.min, max: box.max });
  assert.equal(g.exposures, exposures + 1);          // (EA sums the light over world lengths)
  // the camera turns about the same voxel, and the volume keeps its size on the screen
  assert.deepEqual(g.target, [3, 2, 20]);
  close(g.radius / box.diag, 90 / diag); close(g._home.radius / box.diag, 100 / diag);
});

test("full range is the identity window", () => {
  const g = fake([0, 255]); VolumeGPU.prototype.setWindow.call(g, 0, 255);
  close(g._win[0], 0); close(g._win[1], 1); assert.equal(g.renders, 1);
  assert.equal(g.exposures, 0);   // the window maps values like a LUT: it never triggers a rescale
});

test("the 0..255 axis spans the data's min..max whatever its units", () => {
  const g = fake([0.013, 812.5]);                   // a float volume: texture t = (v - min) / (max - min)
  VolumeGPU.prototype.setWindow.call(g, 51, 102);
  close(g._win[0], 0.2); close(g._win[1], 1 / 0.2);
});

test("windows are not rounded to 256 steps", () => {
  const g = fake(null); VolumeGPU.prototype.setWindow.call(g, 0, 127.6);   // between two 8-bit steps
  close(g._win[1], 255 / 127.6);
});

console.log(`${n} passed`);
