/* Node tests for the format of a saved state (viewer/web/js/state-codec.js).
 * Run: node tests/js/state_codec.test.mjs
 */
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const js = (name) => path.join(path.dirname(fileURLToPath(import.meta.url)), "../../src/ocdkit/viewer/web/js", name);
require(js("state-codec.js"));
const { pack, unpack } = globalThis.ViewerStateCodec;

let n = 0;
const test = async (name, fn) => { await fn(); n++; console.log("ok -", name); };
const bytes = (state) => new Blob(pack(state)).arrayBuffer();

const pixels = 101 * 67;   // no multiple of 4 or 8
let seed = 1;
const random = () => { seed = (seed * 16807) % 2147483647; return seed; };
const masks = {
  empty: new Uint32Array(pixels),
  full: new Uint32Array(pixels).fill(2 ** 32 - 1),
  random: Uint32Array.from({ length: pixels }, random),
};

for (const [name, mask] of Object.entries(masks)) {
  await test(`the ${name} mask comes back as it was`, async () => {
    const state = {
      settings: { name: "\u00e9\u4e2d \ud83d\udd2c", niter: null, list: [1, [2, "3"], {}] },
      labels: {
        width: 101,
        mask,
        affinityGraph: { steps: [[0, 1], [1, 0]], values: Uint8Array.from({ length: 2 * pixels }, (_, i) => mask[i >> 1] & 1) },
        undoStack: [
          { indices: Uint32Array.of(5, 9, 11), before: new Uint32Array(3), after: Uint32Array.of(1, 1, 1) },
          { indices: null, before: mask, after: new Uint32Array(0) },
        ],
        points: Float32Array.of(0.5, -1.25),
      },
    };
    const packed = await bytes(state);
    const back = unpack(packed);
    assert.deepEqual(back, state);
    assert.equal(back.labels.mask.buffer.byteLength, 4 * pixels);   // not the memory of the whole save
  });
}

await test("a view into a larger array is saved alone", async () => {
  const back = unpack(await bytes({ part: masks.random.subarray(3, 7) }));
  assert.deepEqual(back, { part: masks.random.slice(3, 7) });
});

await test("what is not a whole save is refused", async () => {
  const packed = await bytes({ mask: masks.random });
  assert.throws(() => unpack(new TextEncoder().encode('{"mask": "AAAA"}').buffer), /the format is unknown/);
  assert.throws(() => unpack(new ArrayBuffer(0)), /the format is unknown/);
  assert.throws(() => unpack(packed.slice(0, packed.byteLength - 4)));
  assert.throws(() => pack({ mask: new Float64Array(2) }), /cannot save a Float64Array/);
});

console.log(`${n} tests passed`);
