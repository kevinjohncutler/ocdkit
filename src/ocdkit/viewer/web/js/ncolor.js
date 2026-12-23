/* N-color groups of the 2D mask, computed in the page.
 *
 * ViewerNColor.color(labels, width, height) resolves to { colors, n }: one
 * group (1..n, 0 for background) per pixel. Touching cells get different
 * groups. The work runs in a worker (ncolor-worker.js), so the page stays
 * responsive. A 3D volume's groups come from the server, which owns its labels.
 */
(function initViewerNColor(global) {
  'use strict';

  const WORKER_URL = '/static/js/ncolor-worker.js';
  const waiting = new Map();  // call id -> { resolve, reject }
  let worker = null;
  let lastId = 0;

  function start() {
    worker = new Worker(WORKER_URL, { type: 'module' });
    worker.onmessage = ({ data }) => {
      const call = waiting.get(data.id);
      waiting.delete(data.id);
      if (data.error) call.reject(new Error(data.error));
      else call.resolve(data);
    };
    // The worker's file did not load. The next call starts a new one.
    worker.onerror = (evt) => {
      const error = new Error(evt.message || 'the N-color worker did not start');
      worker.terminate();
      worker = null;
      waiting.forEach((call) => call.reject(error));
      waiting.clear();
    };
  }

  function color(labels, width, height) {
    if (!worker) start();
    const copy = new Uint32Array(labels);
    lastId += 1;
    const id = lastId;
    return new Promise((resolve, reject) => {
      waiting.set(id, { resolve, reject });
      worker.postMessage({ id, labels: copy, shape: [height, width] }, [copy.buffer]);
    });
  }

  // N-color is the default for 2D masks: load the engine along with the page.
  if (!(global.__VIEWER_CONFIG__ && global.__VIEWER_CONFIG__.isVolume)) start();

  global.ViewerNColor = { color };
})(typeof window !== 'undefined' ? window : globalThis);
