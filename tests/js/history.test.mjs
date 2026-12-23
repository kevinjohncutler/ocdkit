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
const stroke = (label, first = 0, count = 100) => ({
  indices: Uint32Array.from({ length: count }, (_, i) => first + i),
  before: new Uint32Array(count),
  after: new Uint32Array(count).fill(label),
});
const wholeImage = () => ({
  kind: "color-mode",
  ...H.diff(new Uint32Array(PIXELS).fill(3), null),
  cells: H.diff(null, new Uint32Array(PIXELS).fill(70000)),
  mode: { before: { nColorActive: false }, after: { nColorActive: true } },
});
const labels = (steps) => steps.map((step) => step.after[0]);

await test("a save brings every step back as it was", async () => {
  H.push(stroke(1));
  H.push(wholeImage());
  H.push(stroke(2, 500));
  H.push(stroke(3, 900));
  H.undo();
  const { undo, redo } = lists();   // the page keeps these two
  const before = { undo: undo.slice(), redo: redo.slice() };
  const save = packed();
  H.restore(codec.unpack(await save.arrayBuffer()), PIXELS);
  assert.deepEqual({ undo, redo }, before);
  assert.deepEqual(undo[1], wholeImage());
  assert.equal(packed().size, save.size);   // also the next time
  assert.deepEqual([H.redo().after[0], H.undo().after[0], H.undo().after[0]], [3, 3, 2]);
  assert.equal(H.undo().kind, "color-mode");
});

await test("a step that does not fit takes the older ones with it", () => {
  const good = [1, 2, 3, 4].map((label) => stroke(label));
  const larger = new Uint32Array(PIXELS + 1).fill(3);
  const bad = [
    stroke(5, PIXELS - 99),                                            // of another image
    H.diff(larger, null),
    { ...good[0], cells: H.diff(null, larger) },
    { ...wholeImage(), lengths: new Uint32Array(2) },
    { indices: null, before: larger, after: larger },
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
  for (let label = 1; label <= 5; label += 1) H.push(stroke(label));
  assert.deepEqual(labels(H.getUndoStack()), [3, 4, 5]);
});

await test("the oldest steps go when they need too much memory, but never the newest", () => {
  H.clear();
  H.init({ limit: 200, byteLimit: 3 * 1200 });   // a stroke of 100 pixels has 1200 bytes
  for (let label = 1; label <= 5; label += 1) H.push(stroke(label));
  assert.deepEqual(labels(H.getUndoStack()), [3, 4, 5]);
  H.push({ ...stroke(9, 0, 1), cells: stroke(9, 0, 300) });   // too large for its cells
  assert.equal(H.getUndoCount(), 1);
  H.push(stroke(6));
  assert.deepEqual(labels(H.getUndoStack()), [6]);
});

await test("the difference of two label images leads from each to the other", () => {
  let seed = 1;
  const random = (top) => { seed = (seed * 48271) % 2147483647; return seed % top; };
  const image = (top, run) => {
    const out = new Uint32Array(1000);
    for (let i = 0; i < 1000;) { const v = random(top); for (let k = random(run); k >= 0 && i < 1000; k -= 1) out[i++] = v; }
    return out;
  };
  const empty = new Uint32Array(1000);
  for (let round = 0; round < 50; round += 1) {
    const [a, b] = [image(3, 1 + round), round % 5 ? image(70000, 1 + round) : null];
    const step = H.diff(a, b);
    const c = a.slice();
    H.apply(step, c, "after");
    assert.deepEqual(c, b || empty);
    H.apply(step, c, "before");
    assert.deepEqual(c, a);
    // pixels that are the same on both sides are in no run, and neighbors differ
    step.indices.forEach((start, i) => {
      assert.notEqual(step.before[i], step.after[i]);
      if (i && step.indices[i - 1] + step.lengths[i - 1] === start) {
        assert.ok(step.before[i] !== step.before[i - 1] || step.after[i] !== step.after[i - 1]);
      }
    });
  }
  assert.equal(H.diff(null, null).indices.length, 0);
});

await test("the owner of the steps can take the newest one back itself", () => {
  H.clear();
  assert.equal(H.last(), null);
  [1, 2, 3].forEach((label) => H.push(stroke(label)));
  H.undo();
  assert.equal(H.dropLast().after[0], 2);
  assert.equal(H.last().after[0], 1);
  assert.equal(H.getRedoCount(), 0);
});

console.log(`${n} tests passed`);
