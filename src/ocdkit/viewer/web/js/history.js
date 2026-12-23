(function initViewerHistory(global) {
  'use strict';

  // A step is { indices, before, after }: the pixels that it has changed, and their labels
  // before and after it. With `lengths` as well, each index is the start of a run of so many
  // pixels, see diff(). It can have more for its owner, such as a second set of changes. The
  // step to undo or to redo next is the last one of its list. A save has both lists as they are.
  const state = {
    limit: 200,
    byteLimit: 256 * 1024 * 1024,
    undo: [],
    redo: [],
  };

  function init(options) {
    if (!options || typeof options !== 'object') {
      return;
    }
    if (typeof options.limit === 'number' && options.limit > 0) {
      state.limit = options.limit | 0;
    }
    if (options.byteLimit > 0) {
      state.byteLimit = options.byteLimit;
    }
  }

  function push(step) {
    state.undo.push(step);
    state.redo.length = 0;
    dropOldest();
  }

  // Only the newest step may be larger than the limit. It has to be possible to undo that one.
  function dropOldest() {
    let bytes = 0;
    let first = state.undo.length;
    while (first > 0 && state.undo.length - first < state.limit) {
      bytes += byteSize(state.undo[first - 1]);
      if (bytes > state.byteLimit && first < state.undo.length) break;
      first -= 1;
    }
    state.undo.splice(0, first);
  }

  function byteSize(value) {
    if (!value || typeof value !== 'object') return 0;
    if (ArrayBuffer.isView(value)) return value.byteLength;
    return Object.values(value).reduce((sum, part) => sum + byteSize(part), 0);
  }

  // What has changed between two label images, null for an empty one, as runs of pixels with
  // the same change. Cells are wide, so this is much less than a list of the pixels.
  function diff(before, after) {
    const pixels = (before || after || []).length;
    const indices = [];
    const lengths = [];
    const from = [];
    const to = [];
    let start = 0;
    let b = 0;
    let a = 0;
    for (let i = 0; i <= pixels; i += 1) {
      const nextB = before && i < pixels ? before[i] : 0;
      const nextA = after && i < pixels ? after[i] : 0;
      if (i < pixels && nextB === b && nextA === a) continue;
      if (b !== a) {
        indices.push(start);
        lengths.push(i - start);
        from.push(b);
        to.push(a);
      }
      start = i;
      b = nextB;
      a = nextA;
    }
    return {
      indices: Uint32Array.from(indices),
      lengths: Uint32Array.from(lengths),
      before: Uint32Array.from(from),
      after: Uint32Array.from(to),
    };
  }

  // Give the pixels of a step the labels from one side of it, 'before' or 'after'.
  function apply(step, labels, side) {
    const { indices, lengths } = step;
    const values = step[side];
    for (let i = 0; i < indices.length; i += 1) {
      const end = indices[i] + (lengths ? lengths[i] : 1);
      for (let pixel = indices[i]; pixel < end; pixel += 1) labels[pixel] = values[i];
    }
  }

  // The newest step, null if there is none.
  function last() {
    return state.undo[state.undo.length - 1] || null;
  }

  // Forget the newest step, for a caller that takes it back itself. Those to redo came after it.
  function dropLast() {
    state.redo.length = 0;
    return state.undo.pop();
  }

  function undo() {
    if (!state.undo.length) {
      return null;
    }
    const entry = state.undo.pop();
    state.redo.push(entry);
    return entry;
  }

  function redo() {
    if (!state.redo.length) {
      return null;
    }
    const entry = state.redo.pop();
    state.undo.push(entry);
    return entry;
  }

  function clear() {
    state.undo.length = 0;
    state.redo.length = 0;
  }

  // Take over the lists { undo, redo } of a save, for an image of so many pixels. A step can
  // only be used after the ones that follow it in its list, so one that does not fit ends it.
  function restore(saved, pixels) {
    ['undo', 'redo'].forEach((name) => {
      const steps = saved[name] || [];
      const bad = steps.findLastIndex((step) => !fits(step, pixels));
      state[name].splice(0, state[name].length, ...steps.slice(bad + 1));
    });
    dropOldest();
  }

  function fits({ indices, lengths, before, after, cells }, pixels) {
    if (![indices, before, after].every((array) => array && array.length === indices.length)) return false;
    if (lengths && lengths.length !== indices.length) return false;
    return indices.every((start, i) => start + (lengths ? lengths[i] : 1) <= pixels)
      && (!cells || fits(cells, pixels));
  }

  function getUndoCount() {
    return state.undo.length;
  }

  function getRedoCount() {
    return state.redo.length;
  }

  function getUndoStack() {
    return state.undo;
  }

  function getRedoStack() {
    return state.redo;
  }

  global.ViewerHistory = Object.assign({}, global.ViewerHistory, {
    init,
    push,
    diff,
    apply,
    last,
    dropLast,
    undo,
    redo,
    clear,
    restore,
    getUndoCount,
    getRedoCount,
    getUndoStack,
    getRedoStack,
    getLimit() {
      return state.limit;
    },
    setLimit(limit) {
      if (typeof limit === 'number' && limit > 0) {
        state.limit = limit | 0;
      }
    },
  });
})(typeof window !== 'undefined' ? window : globalThis);
