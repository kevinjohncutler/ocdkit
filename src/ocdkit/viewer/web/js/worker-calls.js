/* Calls to a worker as promises, for work that would keep the page from drawing.
 *
 * ViewerWorker.at(url) returns { start, call }. The worker gets each message with an `id`
 * and answers { id, ...result }, or { id, error } with the reason as text and whatever
 * else its caller has to know. If the worker's file does not load, all calls fail, and the
 * next one starts it again. A page without a server (local-server.js) answers the calls
 * itself, or has the file at another address.
 */
(function initViewerWorker(global) {
  'use strict';

  function at(path) {
    const url = global.ViewerLocal ? global.ViewerLocal.worker(path) : path;
    if (url.call) return url;
    const waiting = new Map();  // call id -> { resolve, reject }
    let worker = null;
    let lastId = 0;

    // Loads the file ahead of the first call.
    function start() {
      if (worker) return;
      worker = new Worker(url, { type: 'module' });
      worker.onmessage = ({ data }) => {
        const call = waiting.get(data.id);
        waiting.delete(data.id);
        if (data.error) call.reject(Object.assign(new Error(data.error), data));
        else call.resolve(data);
      };
      worker.onerror = (evt) => {
        const error = Object.assign(new Error(evt.message || 'the viewer server does not answer'), { mayPass: true });
        worker.terminate();
        worker = null;
        waiting.forEach((call) => call.reject(error));
        waiting.clear();
      };
    }

    function call(message, transfer = []) {
      start();
      lastId += 1;
      const id = lastId;
      return new Promise((resolve, reject) => {
        waiting.set(id, { resolve, reject });
        worker.postMessage({ ...message, id }, transfer);
      });
    }

    return { start, call };
  }

  global.ViewerWorker = { at };
})(typeof window !== 'undefined' ? window : globalThis);
