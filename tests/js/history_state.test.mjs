/* Node tests for saving the viewer state (viewer/web/js/state-persistence.js and
 * history.js): a stroke costs the same in every save, and a change counts as
 * saved only when the server has it.
 * Run: node tests/js/history_state.test.mjs
 */
import assert from "node:assert/strict";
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
require(js("history.js"));
require(js("state-persistence.js"));
const { ViewerHistory: H, ViewerState: S } = globalThis;

let n = 0;
const test = async (name, fn) => { await fn(); n++; console.log("ok -", name); };

// a server that answers when it is told to
const requests = [];
globalThis.fetch = (url, init) => new Promise((resolve, reject) => { requests.push({ url, init, resolve, reject }); });
const answer = (status, body) => ({ ok: status < 400, status, json: async () => body, text: async () => JSON.stringify(body) });
const request = async (k) => { while (requests.length <= k) await new Promise((r) => setTimeout(r, 1)); return requests[k]; };

await test("a stroke is as large in the second save as in the first", () => {
  const pixels = 256 * 256;
  const indices = Uint32Array.from({ length: 100 }, (_, i) => 5000 + i);
  H.push(indices, new Uint32Array(100), new Uint32Array(100).fill(7));
  const first = JSON.stringify(H.serialize(S.encodeHistoryField));
  H.restore(JSON.parse(first), S.decodeHistoryField, pixels);
  assert.deepEqual(H.getUndoStack()[0].indices, indices);
  assert.equal(JSON.stringify(H.serialize(S.encodeHistoryField)).length, first.length);
});

S.init({
  collectViewerState: () => ({ stroke: S.getStateDirtySeq() }),
  getLocalStateKey: () => "",
  getSessionId: () => "session",
  getCurrentImagePath: () => "/images/a.png",
  getImageName: () => "a.png",
});

await test("a save is done when the server has it, not when it is sent", async () => {
  S.scheduleStateSave();
  let done = false;
  const saved = S.saveViewerState().then(() => { done = true; });
  const sent = await request(0);
  assert.equal(sent.init.keepalive, undefined);  // browsers refuse keepalive bodies over 64 KB
  assert.equal(done, false);
  assert.equal(S.isStateDirty(), true);
  sent.resolve(answer(200, { ok: true }));
  await saved;
  assert.equal(S.isStateDirty(), false);
});

await test("a refused save stays unsaved, says so, and works when tried again", async () => {
  S.scheduleStateSave();
  const refused = S.saveViewerState();
  (await request(1)).resolve(answer(413, { ok: false, error: "payload too large" }));
  await assert.rejects(refused, /payload too large/);
  assert.equal(S.isStateDirty(), true);
  const notice = notices.get("unsaved-edits");
  assert.equal(notice.text, "Your edits to a.png are not saved (payload too large).");
  assert.deepEqual(notice.actions.map((a) => a.label), ["Try again"]);
  notice.actions[0].onClick();
  (await request(2)).resolve(answer(200, { ok: true }));
  await S.saveViewerState();
  assert.equal(S.isStateDirty(), false);
  assert.equal(notices.size, 0);
});

await test("a change made while a save is under way goes with the next one", async () => {
  S.scheduleStateSave();
  const first = S.saveViewerState();
  const sent = await request(3);
  S.scheduleStateSave();
  const second = S.saveViewerState();
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(requests.length, 4);  // one request at a time
  sent.resolve(answer(200, { ok: true }));
  await first;
  assert.equal(S.isStateDirty(), true);
  (await request(4)).resolve(answer(200, { ok: true }));
  await second;
  assert.equal(S.isStateDirty(), false);
});

await test("leaving with unsaved edits is up to the user", async () => {
  S.scheduleStateSave();
  let left = false;
  const answered = S.saveBeforeLeaving(() => { left = true; });
  (await request(5)).reject(new TypeError("Failed to fetch"));
  assert.equal(await answered, false);
  const notice = notices.get("unsaved-edits");
  assert.equal(notice.text, "Your edits to a.png are not saved (the viewer server does not answer).");
  assert.deepEqual(notice.actions.map((a) => a.label), ["Try again", "Leave anyway"]);
  notice.actions[1].onClick();
  assert.equal(left, true);
  assert.equal(S.isStateDirty(), false);
  assert.equal(notices.size, 0);
});

console.log(`${n} tests passed`);
process.exit(0);
