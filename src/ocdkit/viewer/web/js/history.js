(function initViewerHistory(global) {
  'use strict';

  // A step is { indices, before, after }: the pixels that it has changed, and their labels
  // before and after it. Without indices it has changed the whole image. The step to undo or
  // to redo next is the last one of its list. A save has both lists as they are.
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

  function push(indices, before, after) {
    state.undo.push({
      indices: indices || null,
      before: before || null,
      after: after || null,
    });
    state.redo.length = 0;
    dropOldest();
    return state.undo.length;
  }

  // Only the newest step may be larger than the limit. It has to be possible to undo that one.
  function dropOldest() {
    let bytes = 0;
    let first = state.undo.length;
    while (first > 0 && state.undo.length - first < state.limit) {
      bytes += Object.values(state.undo[first - 1])
        .reduce((sum, value) => sum + (value ? value.byteLength : 0), 0);
      if (bytes > state.byteLimit && first < state.undo.length) break;
      first -= 1;
    }
    state.undo.splice(0, first);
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

  function fits({ indices, before, after }, pixels) {
    const count = indices ? indices.length : pixels;
    return Boolean(before && after) && before.length === count && after.length === count;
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
