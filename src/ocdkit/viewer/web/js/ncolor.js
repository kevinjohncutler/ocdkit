/* N-color groups of the 2D mask, computed in the page.
 *
 * ViewerNColor.color(labels, width, height) resolves to { colors, n }: one
 * group (1..n, 0 for background) per pixel. Touching cells get different
 * groups. The work runs in a worker (ncolor-worker.js), so the page stays
 * responsive. A 3D volume's groups come from the server, which owns its labels.
 */
(function initViewerNColor(global) {
  'use strict';

  const worker = global.ViewerWorker.at('/static/js/ncolor-worker.js');

  function color(labels, width, height) {
    const copy = new Uint32Array(labels);
    return worker.call({ labels: copy, shape: [height, width] }, [copy.buffer]);
  }

  // N-color is the default for 2D masks: load the engine along with the page.
  if (!(global.__VIEWER_CONFIG__ && global.__VIEWER_CONFIG__.isVolume)) worker.start();

  global.ViewerNColor = { color };
})(typeof window !== 'undefined' ? window : globalThis);
