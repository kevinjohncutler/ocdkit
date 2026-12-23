/* Node test for the life of a 3D view (VolumeGPU): the canvas outlives it, so a
 * destroyed view must leave nothing on the canvas or in the page.
 * Run: node tests/js/volume_lifecycle.test.mjs
 */
import assert from "node:assert/strict";
import v8 from "node:v8";
import vm from "node:vm";
import { VolumeGPU, devices, frames, intervals, makeCanvas, runFrames, send, settle, volume } from "./fake_webgpu.mjs";

let n = 0;
const test = async (name, fn) => { await fn(); n++; console.log("ok -", name); };

let tool = "none";
window.__viewerActiveTool = () => tool;
const click = (canvas) => { send(canvas, "pointerdown"); send(canvas, "pointerup"); };
const create = (canvas, opts, vol = volume([16, 16, 16], () => 1)) => VolumeGPU.create(canvas, vol, { renderMode: "compute", ...opts });

await test("one click is one request and one stroke, however many views the canvas has had", async () => {
  const canvas = makeCanvas();
  for (let i = 1; i <= 3; i++) {
    const picks = [], strokes = [];
    window.__viewerVolume3DPick = (ray, t) => picks.push(t);
    const g = await create(canvas);
    click(canvas);                                             // (no tool: a click only turns the view)
    tool = "fill"; click(canvas);
    assert.deepEqual(picks, ["fill"], `view ${i}`);
    g.setBrushHandler({ active: () => true, radius: () => 3, snap: () => false, value: () => 0, onStroke: (c, v) => strokes.push(v) });
    tool = "erase"; click(canvas);
    assert.deepEqual(strokes, [0], `view ${i}`);
    tool = "none";
    g.destroy();
  }
});

await test("a destroyed view stops drawing and cancels all it had running", async () => {
  const canvas = makeCanvas(), cams = [];
  const g = await create(canvas, { hdr: true, onCameraChange: () => cams.push(1) });
  const device = devices.at(-1);
  let exposures = 0;
  g._updateExposure = () => { exposures++; };
  g.setSpin(true); g.rotateAbout(2, 90); g.setGamma(2); g._scheduleExposure();
  send(canvas, "pointerdown"); send(canvas, "pointermove", { clientX: 260 });
  assert.ok(frames.size >= 4 && intervals.size === 1);         // spin, turn, redraw, drag; the headroom poll
  g.destroy();
  assert.ok(device.destroyed);
  assert.equal(frames.size, 0);
  assert.equal(intervals.size, 0);
  const { submits } = device, moved = cams.length;
  send(canvas, "pointermove", { clientX: 300 }); send(canvas, "wheel", { deltaY: 50 });
  g.render(); g.setGamma(1); runFrames(3); await settle();
  assert.deepEqual([device.submits, cams.length, exposures], [submits, moved, 0]);
});

await test("a destroyed view is released", async () => {
  v8.setFlagsFromString("--expose-gc");
  const gc = vm.runInNewContext("gc"), canvas = makeCanvas();
  const ref = await (async () => { const g = await create(canvas); await settle(); runFrames(2); g.destroy(); return new WeakRef(g); })();
  await settle(); gc(); await settle(); gc();
  assert.equal(ref.deref(), undefined);
});

await test("a lost device is reported once, and destroy() is not a loss", async () => {
  const canvas = makeCanvas();
  let lost = 0;
  const g = await create(canvas, { onLost: () => { lost++; } });
  devices.at(-1).lose();
  await settle();
  assert.equal(lost, 1);
  g.destroy(); await settle();
  assert.equal(lost, 1);
  (await create(canvas, { onLost: () => { lost++; } })).destroy(); await settle();
  assert.equal(lost, 1);
});

await test("a view that cannot be built leaves nothing running", async () => {
  const canvas = makeCanvas(), realFetch = globalThis.fetch;
  let lost = 0;
  const failed = async (cause, vol) => {
    const p = create(canvas, { onLost: () => { lost++; } }, vol);
    await cause(p); await settle();
    assert.ok(devices.at(-1).destroyed);
    assert.deepEqual([frames.size, intervals.size, lost], [0, 0, 0]);
  };
  await failed(async (p) => { await null; await null; await null; devices.at(-1).lose(); await assert.rejects(p, /lost/); });
  await failed((p) => assert.rejects(p, /cannot hold.*3000/), volume([1, 1, 3000]));
  const initCamera = VolumeGPU.prototype._initCamera;
  VolumeGPU.prototype._initCamera = () => { throw new Error("no camera"); };
  try { await failed((p) => assert.rejects(p, /no camera/)); } finally { VolumeGPU.prototype._initCamera = initCamera; }
  globalThis.fetch = async () => { throw new Error("no server"); };
  try { await failed((p) => assert.rejects(p, /no server/)); } finally { globalThis.fetch = realFetch; }
});

console.log(`${n} passed`);
process.exit(0);
