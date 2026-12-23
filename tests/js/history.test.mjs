/* Node tests for the steps to undo and redo (viewer/web/js/history.js): they come
 * back from a save as they were, and their memory has a limit.
 * Run: node tests/js/history.test.mjs
 */
import assert from "node:assert/strict";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const js = (name) => path.join(path.dirname(fileURLToPath(import.meta.url)), "../../src/ocdkit/viewer/web/js", name);
require(js("state-codec.js"));
require(js("history.js"));
const { ViewerHistory: H, ViewerStateCodec: codec } = globalThis;

let n = 0;
const test = async (name, fn) => { await fn(); n++; console.log("ok -", name); };

const PIXELS = 256 * 256;
const lists = () => ({ undo: H.getUndoStack(), redo: H.getRedoStack() });
const packed = () => new Blob(codec.pack(lists()));
const stroke = (label, first = 0, count = 100) => [
  Uint32Array.from({ length: count }, (_, i) => first + i), new Uint32Array(count), new Uint32Array(count).fill(label)];
const wholeImage = () => [null, new Uint32Array(PIXELS).fill(3), new Uint32Array(PIXELS)];
const labels = (steps) => steps.map((step) => step.after[0]);

await test("a save brings every step back as it was", async () => {
  H.push(...stroke(1));
  H.push(...wholeImage());
  H.push(...stroke(2, 500));
  H.push(...stroke(3, 900));
  H.undo();
  const { undo, redo } = lists();   // the page keeps these two
  const before = { undo: undo.slice(), redo: redo.slice() };
  const save = packed();
  H.restore(codec.unpack(await save.arrayBuffer()), PIXELS);
  assert.deepEqual({ undo, redo }, before);
  assert.equal(undo[1].indices, null);
  assert.equal(packed().size, save.size);   // also the next time
  assert.deepEqual([H.redo().after[0], H.undo().after[0], H.undo().after[0]], [3, 3, 2]);
  assert.equal(H.undo().indices, null);
});

await test("a step that does not fit takes the older ones with it", () => {
  const step = ([indices, before, after]) => ({ indices, before, after });
  const good = [1, 2, 3, 4].map((label) => step(stroke(label)));
  const bad = [
    step([null, new Uint32Array(9), new Uint32Array(9)]),              // of another image
    { ...good[0], before: new Uint32Array(99) },
    { ...good[0], after: null },
  ];
  for (const damaged of bad) {
    H.restore({ undo: [good[0], damaged, good[1], good[2]], redo: [damaged, good[3]] }, PIXELS);
    assert.deepEqual([labels(H.getUndoStack()), labels(H.getRedoStack())], [[2, 3], [4]]);
  }
  H.restore({ undo: good, redo: [] }, PIXELS);
  assert.deepEqual(labels(H.getUndoStack()), [1, 2, 3, 4]);
  H.restore({}, PIXELS);   // nothing is saved
  assert.deepEqual(lists(), { undo: [], redo: [] });
});

await test("the oldest steps go when there are too many", () => {
  H.init({ limit: 3 });
  for (let label = 1; label <= 5; label += 1) H.push(...stroke(label));
  assert.deepEqual(labels(H.getUndoStack()), [3, 4, 5]);
});

await test("the oldest steps go when they need too much memory, but never the newest", () => {
  H.clear();
  H.init({ limit: 200, byteLimit: 3 * 1200 });   // a stroke of 100 pixels has 1200 bytes
  for (let label = 1; label <= 5; label += 1) H.push(...stroke(label));
  assert.deepEqual(labels(H.getUndoStack()), [3, 4, 5]);
  H.push(...wholeImage());
  assert.equal(H.getUndoCount(), 1);
  H.push(...stroke(6));
  assert.deepEqual(labels(H.getUndoStack()), [6]);
});

console.log(`${n} tests passed`);
