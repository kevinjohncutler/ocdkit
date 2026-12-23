// Colors label images with the ncolor engine, off the page's main thread.
// js/ncolor.js starts this file as a module worker and is its only client.
import { createNcolor } from '../vendor/ncolor/ncolor.mjs';

const engine = createNcolor({ threads: 1 });

self.onmessage = async ({ data: { id, labels, shape } }) => {
  try {
    const nc = await engine;
    // Number the cells 1..N first. Zero is named as the background because a
    // mask that covers every pixel has no zero, and would lose its lowest label.
    const cells = nc.formatLabels(labels, shape, { background: 0 });
    const { colors, n } = nc.label(cells.labels, shape, { maxDepth: 20, expand: true, formatInput: false });
    self.postMessage({ id, colors, n }, [colors.buffer]);
  } catch (err) {
    self.postMessage({ id, error: String((err && err.message) || err) });
  }
};
