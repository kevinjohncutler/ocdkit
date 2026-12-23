/* Node tests for saving the viewer state (viewer/web/js/state-persistence.js,
 * state-worker.js, and history.js): a stroke costs the same in every save, and a
 * change counts as saved only when the server has it.
 * Run: node tests/js/history_state.test.mjs
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const js = (name) => path.join(path.dirname(fileURLToPath(import.meta.url)), "../../src/ocdkit/viewer/web/js", name);

const notices = new Map();
globalThis.window = globalThis;
globalThis.ViewerNotice = {
  show: (id, text, { actions = [] } = {}) => notices.set(id, { text, actions }),
  hide: (id) => notices.delete(id),
};
// the worker of the page, in this thread
const workerCode = readFileSync(js("state-worker.js"), "utf8").replace("import './state-codec.js';", "");
globalThis.Worker = class {
  constructor() {
    const self = {
      ViewerStateCodec: globalThis.ViewerStateCodec,
      postMessage: (data) => queueMicrotask(() => this.onmessage({ data: structuredClone(data) })),
    };
    new Function("self", workerCode)(self);
    this.postMessage = (data) => self.onmessage({ data: structuredClone(data) });
  }
};
require(js("history.js"));
require(js("state-codec.js"));
require(js("worker-calls.js"));
require(js("state-persistence.js"));
const { ViewerHistory: H, ViewerState: S, ViewerStateCodec: codec } = globalThis;

let n = 0;
const test = async (name, fn) => { await fn(); n++; console.log("ok -", name); };

// a server that answers when it is told to
const requests = [];
globalThis.fetch = (url, init) => new Promise((resolve, reject) => { requests.push({ url, init, resolve, reject }); });
const answer = (status, body) => new Response(JSON.stringify(body), { status });
const answerSave = (state) => new Response(new Blob(codec.pack(state)), { headers: { "X-Revision": "3" } });
const received = async (sent) => {   // what the browser on the other side gets
  const stream = sent.init.body.stream().pipeThrough(new DecompressionStream("gzip"));
  return codec.unpack(await new Response(stream).arrayBuffer());
};
const mask = (...labels) => Uint32Array.from({ length: 8 }, (_, i) => labels[i] || 0);
const stored = { settings: { timestamp: 5, tool: "erase" }, labels: { width: 4, height: 2, mask: mask(5) } };
const kept = new Map();
globalThis.localStorage = {
  getItem: (key) => kept.get(key) ?? null,
  setItem: (key, value) => kept.set(key, value),
  removeItem: (key) => kept.delete(key),
};
let answered = 0;
const nextRequest = async () => {
  while (requests.length === answered) await new Promise((r) => setTimeout(r, 1));
  answered += 1;
  return requests[answered - 1];
};

await test("a stroke is as large in the second save as in the first", async () => {
  const indices = Uint32Array.from({ length: 100 }, (_, i) => 5000 + i);
  H.push(indices, new Uint32Array(100), new Uint32Array(100).fill(7));
  const save = () => new Blob(codec.pack(H.serialize()));
  const first = save();
  H.restore(codec.unpack(await first.arrayBuffer()));
  assert.deepEqual(H.getUndoStack()[0].indices, indices);
  assert.equal(save().size, first.size);
});

let stroke = 0;
let view = 1;
let reopened = 0;
S.init({
  collectLabels: () => ({ width: 4, height: 2, mask: mask(++stroke) }),
  collectSettings: () => ({ timestamp: 9, view }),
  reopenImage: () => { reopened += 1; },
});
const a = { name: "a.png", width: 4, height: 2, localKey: "VIEWER_STATE:a", key: "aa" };
const open = async (image) => {
  const opening = S.openImage({ ...image });
  const saved = await opening.saved;
  opening.ready();
  return saved;
};
const baseOf = (sent) => new URL(sent.url, "http://viewer").searchParams.get("base");
await open(a);

await test("nothing is saved before the page shows the image", async () => {
  const opening = S.openImage({ ...a });
  S.scheduleStateSave();
  assert.equal(S.isStateDirty(), false);
  await opening.saved;
  opening.ready();
  S.scheduleStateSave();
  assert.equal(S.isStateDirty(), true);
  await open(a);
  assert.equal(requests.length, 0);
});

await test("a save is done when the server has it, not when it is sent", async () => {
  S.scheduleStateSave();
  let done = false;
  const saved = S.saveViewerState().then(() => { done = true; });
  const sent = await nextRequest();
  assert.equal(sent.init.keepalive, undefined);  // browsers refuse keepalive bodies over 64 KB
  assert.equal(done, false);
  assert.equal(S.isStateDirty(), true);
  assert.deepEqual(await received(sent), { settings: { timestamp: 9, view: 1 }, labels: { width: 4, height: 2, mask: mask(stroke) } });
  sent.resolve(answer(200, { ok: true, revision: 7 }));
  await saved;
  assert.equal(S.isStateDirty(), false);
  assert.deepEqual(JSON.parse(kept.get("VIEWER_STATE:a")), { timestamp: 9, view: 1 });  // no labels in the browser
});

await test("a zoom step is saved in the browser and leaves the labels alone", async () => {
  view = 2;
  S.scheduleSettingsSave();
  assert.equal(S.isStateDirty(), false);
  assert.equal(JSON.parse(kept.get("VIEWER_STATE:a")).view, 1);
  assert.equal(await S.saveBeforeLeaving(), true);   // does not wait for the timer
  assert.equal(JSON.parse(kept.get("VIEWER_STATE:a")).view, 2);
  assert.equal(requests.length, answered);
});

await test("the labels of a volume are not sent", async () => {
  await open({ name: "stack.tif", width: 4, height: 2, localKey: "VIEWER_STATE:stack" });
  S.scheduleStateSave();
  assert.equal(S.isStateDirty(), false);
  S.saveNow();
  assert.equal(JSON.parse(kept.get("VIEWER_STATE:stack")).view, 2);
  assert.equal(requests.length, answered);
  await open(a);
  S.scheduleStateSave();
  const saved = S.saveViewerState();
  (await nextRequest()).resolve(answer(200, { ok: true, revision: 7 }));
  await saved;
});

await test("a refused save stays unsaved, says so, and works when tried again", async () => {
  S.scheduleStateSave();
  const refused = S.saveViewerState();
  const sent = await nextRequest();
  assert.equal(baseOf(sent), "7");
  sent.resolve(answer(413, { ok: false, error: "payload too large" }));
  await assert.rejects(refused, /payload too large/);
  assert.equal(S.isStateDirty(), true);
  const notice = notices.get("unsaved-edits");
  assert.equal(notice.text, "Your edits to a.png are not saved (payload too large).");
  assert.deepEqual(notice.actions.map((a) => a.label), ["Try again"]);
  notice.actions[0].onClick();
  (await nextRequest()).resolve(answer(200, { ok: true }));
  await S.saveViewerState();
  assert.equal(S.isStateDirty(), false);
  assert.equal(notices.size, 0);
});

await test("a change made while a save is under way goes with the next one", async () => {
  S.scheduleStateSave();
  const first = S.saveViewerState();
  const sent = await nextRequest();
  S.scheduleStateSave();
  const second = S.saveViewerState();
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(requests.length, answered);  // one request at a time
  sent.resolve(answer(200, { ok: true }));
  await first;
  assert.equal(S.isStateDirty(), true);
  (await nextRequest()).resolve(answer(200, { ok: true }));
  await second;
  assert.equal(S.isStateDirty(), false);
});

await test("leaving with unsaved edits is up to the user", async () => {
  S.scheduleStateSave();
  let left = false;
  const answered = S.saveBeforeLeaving(() => { left = true; });
  (await nextRequest()).reject(new TypeError("Failed to fetch"));
  assert.equal(await answered, false);
  const notice = notices.get("unsaved-edits");
  assert.equal(notice.text, "Your edits to a.png are not saved (the viewer server does not answer).");
  assert.deepEqual(notice.actions.map((a) => a.label), ["Try again", "Leave anyway"]);
  notice.actions[1].onClick();
  assert.equal(left, true);
  assert.equal(S.isStateDirty(), false);
  assert.equal(notices.size, 0);
});

await test("another window's edits are replaced only if the user says so", async () => {
  for (const choice of ["Keep mine", "Reload"]) {
    await open(a);
    S.scheduleStateSave();
    const refused = S.saveViewerState();
    (await nextRequest()).resolve(answer(409, { error: "another window has saved other edits", detail: { revision: 12 } }));
    await assert.rejects(refused);
    const notice = notices.get("unsaved-edits");
    assert.equal(notice.text, "Your edits to a.png are not saved (another window has saved other edits).");
    assert.deepEqual(notice.actions.map((action) => action.label), ["Reload", "Keep mine"]);
    notice.actions.find((action) => action.label === choice).onClick();
    if (choice === "Reload") {
      assert.equal(reopened, 1);
      assert.equal(S.isStateDirty(), false);
      assert.equal(requests.length, answered);
    } else {
      const sent = await nextRequest();
      assert.equal(baseOf(sent), "12");
      sent.resolve(answer(200, { ok: true, revision: 13 }));
      await S.saveViewerState();
      assert.equal(S.isStateDirty(), false);
    }
    assert.equal(notices.size, 0);
  }
});

await test("the newer settings win, and the labels are the server's", async () => {
  for (const [timestamp, tool] of [[4, "erase"], [6, "draw"]]) {
    kept.set("VIEWER_STATE:a", JSON.stringify({ timestamp, tool: "draw", mask: "old" }));
    const opened = open({ ...a, exists: true });
    (await nextRequest()).resolve(answerSave(stored));
    assert.deepEqual(await opened, { timestamp: Math.max(timestamp, 5), tool, ...stored.labels });
  }
});

await test("edits that cannot be loaded are not replaced by the next save", async () => {
  for (const [response, reason] of [
    [answer(500, { error: "disk error" }), "disk error"],
    [answerSave({ ...stored, labels: { width: 9, height: 9 } }), "they are for an image of 9 x 9 pixels"],
    [answer(200, stored), "the format is unknown"],
  ]) {
    kept.clear();
    const opened = open({ ...a, exists: true });
    (await nextRequest()).resolve(response);
    assert.equal(await opened, null);
    assert.equal(notices.get("unreadable-edits").text, `The saved edits of a.png could not be loaded (${reason}).`);
    S.scheduleStateSave();
    const saved = S.saveViewerState();
    const sent = await nextRequest();
    assert.equal(baseOf(sent), "0");  // the server refuses this
    sent.resolve(answer(200, { ok: true, revision: 4 }));
    await saved;
  }
});

await test("labels that an earlier version kept in the browser go to the server", async () => {
  const base64 = (array) => S.base64FromUint8(new Uint8Array(array.buffer));
  const old = {
    timestamp: 1, width: 4, height: 2, mask: base64(mask(3, 3)), outline: "AAAAAAAAAAA=", nColorInstanceMask: null,
    affinityGraph: { width: 4, height: 2, steps: [[0, 1]], encoded: base64(new Uint8Array(8).fill(1)) },
    undoStack: [{ indices: base64(Uint32Array.of(1)), before: base64(Uint32Array.of(0)), after: base64(Uint32Array.of(3)) }],
    redoStack: [],
  };
  kept.set("VIEWER_STATE:a", JSON.stringify(old));
  const opened = await open(a);
  assert.deepEqual(opened.mask, mask(3, 3));
  assert.equal(opened.timestamp, 1);
  assert.deepEqual(opened.affinityGraph, { width: 4, height: 2, steps: [[0, 1]], values: new Uint8Array(8).fill(1) });
  assert.deepEqual(opened.undoStack, [{ indices: Uint32Array.of(1), before: Uint32Array.of(0), after: Uint32Array.of(3) }]);
  assert.equal(S.isStateDirty(), true);
  S.scheduleSettingsSave();
  S.saveNow();
  (await nextRequest()).resolve(answer(500, { error: "disk error" }));
  while (!notices.has("unsaved-edits")) await new Promise((r) => setTimeout(r, 1));
  assert.deepEqual(JSON.parse(kept.get("VIEWER_STATE:a")), old);   // still the only copy
  const saved = S.saveViewerState();
  (await nextRequest()).resolve(answer(200, { ok: true, revision: 1 }));
  await saved;
  assert.deepEqual(JSON.parse(kept.get("VIEWER_STATE:a")), { timestamp: 9, view: 2 });

  kept.set("VIEWER_STATE:a", JSON.stringify({ ...old, width: 5 }));   // the file has changed since
  assert.equal((await open(a)).mask, undefined);
  assert.equal(S.isStateDirty(), false);
  kept.set("VIEWER_STATE:a", JSON.stringify({ ...old, mask: "no base64!" }));
  assert.equal((await open(a)).mask, undefined);
  assert.equal(notices.has("unreadable-edits"), true);
  kept.clear();
});

await test("an answer for the image before this one changes nothing here", async () => {
  const slow = S.openImage({ ...a, exists: true });
  const sent = await nextRequest();
  await open({ ...a, name: "b.png", key: "bb" });
  assert.equal(slow.isCurrent(), false);
  sent.resolve(answer(500, { error: "disk error" }));
  await slow.saved;
  slow.ready();
  assert.equal(notices.size, 0);
  assert.equal(S.isStateDirty(), false);
});

console.log(`${n} tests passed`);
process.exit(0);
