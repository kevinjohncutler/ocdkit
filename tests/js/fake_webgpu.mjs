/* A browser for the 3D view's tests, without a GPU: devices that record what
 * reaches them, a canvas that is a real EventTarget, and animation frames that
 * run when the test says so. Loads the real volume3d-gpu.js.
 */
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const src = path.join(path.dirname(fileURLToPath(import.meta.url)), "../../src/ocdkit");
const noop = () => {};

// what a page keeps running, by id: a view must leave none of it behind
export const frames = new Map(), intervals = new Set();
let nextId = 0;
globalThis.requestAnimationFrame = (cb) => { frames.set(++nextId, cb); return nextId; };
globalThis.cancelAnimationFrame = (id) => { frames.delete(id); };
const { setInterval: realSetInterval, clearInterval: realClearInterval } = globalThis;
globalThis.setInterval = (...a) => { const t = realSetInterval(...a); intervals.add(t); return t; };
globalThis.clearInterval = (t) => { intervals.delete(t); realClearInterval(t); };

/** Run the animation frames that are due, `n` times (each may ask for more). */
export function runFrames(n = 1) {
  for (let i = 0; i < n; i++) {
    const due = [...frames.values()];
    frames.clear();
    due.forEach((cb) => cb(performance.now()));
  }
}
/** Let promises and zero-delay timers finish. */
export const settle = () => new Promise((r) => setTimeout(r, 5));

export const devices = [];
function fakeDevice() {
  const pass = { setPipeline: noop, setBindGroup: noop, setVertexBuffer: noop, dispatchWorkgroups: noop, draw: noop, end: noop };
  const device = {
    limits: { maxTextureDimension2D: 8192, maxTextureDimension3D: 2048 },
    submits: 0, textures: [], writes: [], destroyed: false,
    destroy() { this.destroyed = true; this.lose("destroyed"); },
    createTexture(d) { const t = { ...d, createView: () => ({}), destroy: noop }; this.textures.push(t); return t; },
    createCommandEncoder: () => ({ beginComputePass: () => pass, beginRenderPass: () => pass, finish: () => ({}) }),
    queue: {
      writeTexture(dst, data, layout, size) { device.writes.push({ texture: dst.texture, origin: dst.origin, data, size }); },
      writeBuffer: noop, submit() { device.submits++; }, onSubmittedWorkDone: async () => {},
    },
  };
  device.lost = new Promise((resolve) => { device.lose = (reason = "unknown") => resolve({ reason, message: reason }); });
  for (const k of ["Buffer", "ShaderModule", "BindGroupLayout", "PipelineLayout", "BindGroup", "ComputePipeline", "RenderPipeline"])
    device["create" + k] = () => ({});
  devices.push(device);
  return device;
}

globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
globalThis.GPUTextureUsage = { COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8 };
globalThis.GPUBufferUsage = { COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64 };
Object.defineProperty(globalThis, "navigator", { configurable: true, value: {
  gpu: { requestAdapter: async () => ({ requestDevice: async () => fakeDevice() }) } } });
globalThis.fetch = async () => ({ text: async () => "" });
globalThis.window = { devicePixelRatio: 1, HdrHeadroom: require(path.join(src, "plot/web/hdr_headroom.js")) };

export const { VolumeGPU } = require(path.join(src, "viewer/web/js/volume3d-gpu.js"));

export function makeCanvas(size = 400) {
  return Object.assign(new EventTarget(), {
    width: size, height: size, clientWidth: size, clientHeight: size,
    setPointerCapture: noop, releasePointerCapture: noop,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: size, height: size }),
    getContext: () => ({ configure: noop, unconfigure: noop, getCurrentTexture: () => ({ createView: () => ({}) }) }),
  });
}
/** Send a pointer or wheel event to the canvas (the middle of it by default). */
export function send(canvas, type, props = {}) {
  canvas.dispatchEvent(Object.assign(new Event(type, { cancelable: true }),
    { button: 0, shiftKey: false, clientX: canvas.clientWidth / 2, clientY: canvas.clientHeight / 2, pointerId: 1, deltaY: 0 }, props));
}

/** A decoded volume as volume-mode.js hands it over (GET /api/volume_raw). */
export function volume([NZ, NY, NX], label = () => 0) {
  const mask = new Uint8Array(NZ * NY * NX);
  for (let i = 0; i < mask.length; i++) mask[i] = label(i % NX, Math.floor(i / NX) % NY, Math.floor(i / (NX * NY)));
  return { meta: { depth: NZ, height: NY, width: NX }, image: null, mask: { data: mask },
           imageF16: { data: new Uint16Array(mask.length).fill(0x3800) } };   // (0.5 everywhere)
}
