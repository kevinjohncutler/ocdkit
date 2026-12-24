/* Node test for the WebGPU devices of a page (gpu_device.js): one for all figures, and none
 * where the browser's device cannot draw on a page.
 * Run: node tests/js/gpu_device.test.mjs
 */
import assert from "node:assert/strict";
import { VolumeGPU, devices, makeCanvas, settle, volume } from "./fake_webgpu.mjs";

let n = 0;
const test = async (name, fn) => { await fn(); n++; console.log("ok -", name); };
const { OcdGpu } = window;

await test("a page shares one device, and gets a new one after it was lost", async () => {
  const first = await OcdGpu.getDevice();
  assert.equal(await OcdGpu.getDevice(), first);
  first.lose();
  await settle();
  const second = await OcdGpu.getDevice();
  assert.ok(second && second !== first);
  assert.notEqual(await OcdGpu.openDevice(), second);
});

await test("a page that had a device waits for the browser's next graphics process", async () => {
  const { requestAdapter } = navigator.gpu;
  let asked = 0;
  navigator.gpu.requestAdapter = async () => (++asked < 3 ? null : requestAdapter());
  try { assert.ok(await OcdGpu.openDevice()); } finally { Object.assign(navigator.gpu, { requestAdapter }); }
  assert.equal(asked, 3);
});

await test("a device that is lost at its first canvas is no device", async () => {
  const { createElement } = document, { warn } = console, warnings = [];
  console.warn = (...parts) => warnings.push(parts.join(" "));
  document.createElement = () => {
    const canvas = makeCanvas(), context = canvas.getContext();
    return Object.assign(canvas, { getContext: () => ({ ...context, getCurrentTexture() {
      devices.at(-1).lose(); return context.getCurrentTexture(); } }) });
  };
  try {
    assert.equal(await OcdGpu.openDevice(), null);
    assert.equal(await VolumeGPU.create(makeCanvas(), volume([16, 16, 16], () => 1)), null);
    assert.equal(warnings.length, 2);
  } finally { Object.assign(document, { createElement }); Object.assign(console, { warn }); }
  assert.ok(await OcdGpu.openDevice());
});

console.log(`${n} passed`);
