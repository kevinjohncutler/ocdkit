/*
 * OcdGpu: a WebGPU device that can draw on the page.
 *
 * A browser can offer a device that cannot. Chrome on Linux does when WebGPU was turned on
 * by hand and the page itself is drawn in software: the first canvas loses the device, and
 * drawing on ends the browser's graphics process. So every device is tried on a canvas of its
 * own first, and the caller falls back to WebGL or the plain image when there is none.
 *
 *   const device = await OcdGpu.getDevice();      // shared by the whole page, or null
 *   const own = await OcdGpu.openDevice({ powerPreference: 'high-performance' });
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.OcdGpu = root.OcdGpu || factory();     // (every figure of a notebook brings this file)
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  let hadOne = false;
  /** A new device, or null. `describe(adapter)` gives its descriptor. */
  async function openDevice(options, describe) {
    if (typeof navigator === 'undefined' || !navigator.gpu) return null;
    try {
      let adapter = await navigator.gpu.requestAdapter(options);
      // After its graphics process ended, the browser has none until the next one runs.
      for (let i = 0; i < 10 && !adapter && hadOne; i++) {
        await new Promise((done) => setTimeout(done, 300));
        adapter = await navigator.gpu.requestAdapter(options);
      }
      if (!adapter) return null;
      const device = await adapter.requestDevice(describe && describe(adapter));
      const trial = document.createElement('canvas').getContext('webgpu');
      device.pushErrorScope('validation');
      trial.configure({ device, format: navigator.gpu.getPreferredCanvasFormat() });
      trial.getCurrentTexture();
      const problem = await Promise.race([device.lost, device.popErrorScope()]);
      trial.unconfigure();
      if (!problem) { hadOne = true; return device; }
      console.warn('WebGPU cannot draw on this page:', problem.message);
    } catch (e) { console.warn('WebGPU is not usable:', e); }
    return null;
  }

  let shared = null;
  /** The page's one device, or null. A lost one is replaced at the next call. */
  function getDevice() {
    if (!shared) {
      const asked = shared = openDevice();
      asked.then((device) => device && device.lost).then(() => { if (shared === asked) shared = null; });
    }
    return shared;
  }

  return { openDevice, getDevice };
}));
