/* Node test for a 3D view of a volume with an axis too long for a texture. The view holds
 * every k-th voxel of that axis; its box, picks, and brush stay in the volume's voxels.
 * Run: node tests/js/thinned_volume.test.mjs
 */
import assert from "node:assert/strict";
import { VolumeGPU, makeCanvas, volume } from "./fake_webgpu.mjs";

let n = 0;
const test = async (name, fn) => { await fn(); n++; console.log("ok -", name); };

// 47 x 20 x 12 voxels (x, y, z) in blocks of one value: the same picture from every
// voxel as from one per block (the last block along x is cut off by the volume's end)
const SHAPE = [12, 20, 47], STEP = [4, 3, 1], scale = [1, 1, 1.5];
const blocks = (some) => (x, y, z) => {
  const s = Math.sin((x - x % STEP[0]) * 12.9 + (y - y % STEP[1]) * 78.2 + z * 37.7) * 43758.5;
  return s - Math.floor(s) < some ? 1 : 0;
};
const view = async (step, some = 0.05) => {
  const g = await VolumeGPU.create(makeCanvas(), volume(SHAPE, blocks(some), step), { scale });
  g.setWindow(254, 255);                                       // (only the labels show)
  g.setCamera({ orient: [0.3, 0.5, 0.1, 0.8].map((v) => v / Math.hypot(0.3, 0.5, 0.1, 0.8)), radius: 60 });
  return g;
};
const thinned = await view(STEP), whole = await view([1, 1, 1]);

await test("the textures hold one voxel per block, the box is the volume's", () => {
  assert.deepEqual(thinned.volTex.size, [12, 7, 12]);
  assert.deepEqual(thinned.labTex.size, [12, 7, 12]);
  assert.deepEqual(thinned.pickRayWorld(150, 170), whole.pickRayWorld(150, 170));   // (what the server picks with)
});

await test("the brush lands on the block that is drawn under the cursor", () => {
  let hits = 0;
  for (let py = 5; py < 400; py += 13) for (let px = 5; px < 400; px += 13) {
    const a = thinned.pickBrush(px, py), b = whole.pickBrush(px, py);
    assert.equal(!a, !b, `at ${px}, ${py}`);
    if (!a) continue;
    hits++;
    const block = (hit) => hit.voxel.map((v, i) => Math.floor(v / STEP[i]));
    assert.deepEqual(block(a), block(b), `at ${px}, ${py}`);
    a.point.forEach((v, i) => assert.equal(Math.floor(v), a.voxel[i]));
  }
  assert.ok(hits > 100, `${hits} hits`);
});

await test("a stroke changes the voxels it changes in the volume", async () => {
  const some = await view(STEP, 0), all = await view([1, 1, 1], 0), [NX, NY] = [47, 20];
  for (const [center, radius, value] of [[[23.5, 9.5, 5.5], 5, 1], [[45.2, 18.9, 11], 3.3, 2], [[26, 10, 6], 2, 0]]) {
    some.stampLabels(center, radius, value); all.stampLabels(center, radius, value);
  }
  let painted = 0;
  some._labHost.forEach((label, i) => {
    const x = i % 12, y = Math.floor(i / 12) % 7, z = Math.floor(i / 84);
    assert.equal(label, all._labHost[(z * NY + y * STEP[1]) * NX + x * STEP[0]]);
    painted += label > 0;
  });
  assert.ok(painted > 20, `${painted} painted`);
});

await test("the glow of a ray does not depend on how many of its voxels are held", async () => {
  const values = [];
  for (const step of [[4, 1, 1], [1, 1, 1]]) {
    const g = await VolumeGPU.create(makeCanvas(), volume([12, 20, 48], () => 0, step));
    g._updateExposure();
    values.push(g._eaExposure);
  }
  assert.ok(Math.abs(values[0] - values[1]) < 1e-6, `${values}`);
});

await test("the depth cue's box ends with the volume", async () => {
  const g = await view(STEP, 0.5);
  g.setWindow(0, 255);
  assert.deepEqual(g._cueBox, { min: [-23.5, -10, -9], max: [23.5, 10, 9] });
});

await test("the volume is asked for once the device can say what it holds", async () => {
  const limits = [];
  await VolumeGPU.create(makeCanvas(), async (limit) => { limits.push(limit); return volume(SHAPE); });
  assert.deepEqual(limits, [2048]);
});

console.log(`${n} passed`);
process.exit(0);
