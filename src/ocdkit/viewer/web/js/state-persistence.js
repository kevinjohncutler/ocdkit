/**
 * ViewerState — State persistence, binary encoding helpers, and debug logging.
 *
 * Exports to window.ViewerState following the existing IIFE + classic script pattern.
 * No ES modules — PyWebView breaks with type="module".
 */
(function (global) {
  'use strict';

  // ---------------------------------------------------------------------------
  // Binary encoding / decoding helpers
  // ---------------------------------------------------------------------------

  function base64FromUint8(bytes) {
    var binary = '';
    var chunk = 0x8000;
    for (var i = 0; i < bytes.length; i += chunk) {
      var sub = bytes.subarray(i, i + chunk);
      binary += String.fromCharCode.apply(null, sub);
    }
    return btoa(binary);
  }

  function decodeBase64ToUint8(encoded) {
    if (!encoded) {
      return new Uint8Array(0);
    }
    var binary = atob(encoded);
    var len = binary.length;
    var bytes = new Uint8Array(len);
    for (var i = 0; i < len; i += 1) {
      bytes[i] = binary.charCodeAt(i);
    }
    return bytes;
  }

  function base64FromUint32(array) {
    if (!array || array.length === 0) {
      return '';
    }
    var bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
    return base64FromUint8(bytes);
  }

  function uint32FromBase64(encoded, expectedLength) {
    var bytes = decodeBase64ToUint8(encoded);
    if (bytes.length % 4 !== 0) {
      throw new Error('uint32FromBase64 length mismatch');
    }
    var view = new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    if (typeof expectedLength === 'number' && expectedLength > 0 && view.length !== expectedLength) {
      var copy = new Uint32Array(expectedLength);
      copy.set(view.subarray(0, Math.min(view.length, expectedLength)));
      return copy;
    }
    return view;
  }

  function base64FromUint8Array(array) {
    if (!array || array.length === 0) {
      return '';
    }
    return base64FromUint8(array instanceof Uint8Array ? array : new Uint8Array(array.buffer));
  }

  // ---------------------------------------------------------------------------
  // History serialization helpers
  // ---------------------------------------------------------------------------

  function encodeHistoryField(array) {
    if (!array || array.length === 0) {
      return '';
    }
    var view = array instanceof Uint32Array ? array : new Uint32Array(array);
    return base64FromUint32(view);
  }

  function decodeHistoryField(value, expectedLength) {
    if (value == null || value === '') {
      if (typeof expectedLength === 'number' && expectedLength > 0) {
        return new Uint32Array(expectedLength);
      }
      return new Uint32Array(0);
    }
    if (value instanceof Uint32Array) {
      if (typeof expectedLength === 'number' && expectedLength > 0 && value.length !== expectedLength) {
        var copy = new Uint32Array(expectedLength);
        copy.set(value.subarray(0, Math.min(value.length, expectedLength)));
        return copy;
      }
      return value;
    }
    if (Array.isArray(value)) {
      return new Uint32Array(value);
    }
    if (typeof value === 'string') {
      return uint32FromBase64(value, expectedLength);
    }
    return new Uint32Array(0);
  }

  // ---------------------------------------------------------------------------
  // Debug logging
  // ---------------------------------------------------------------------------

  var _debugStateSaveFlag = false;
  var _logFn = null;

  function stateDebugEnabled() {
    if (_debugStateSaveFlag) {
      return true;
    }
    if (typeof window !== 'undefined' && window.__VIEWER_SAVE_DEBUG__) {
      return Boolean(window.__VIEWER_SAVE_DEBUG__);
    }
    return false;
  }

  function formatStateDebugPart(part) {
    if (part === null || part === undefined) {
      return String(part);
    }
    if (typeof part === 'object') {
      try {
        return JSON.stringify(part);
      } catch (_) {
        return Object.prototype.toString.call(part);
      }
    }
    return String(part);
  }

  function stateDebugLog() {
    if (!stateDebugEnabled()) {
      return;
    }
    var parts = Array.prototype.slice.call(arguments);
    var message = parts.map(function (part) { return formatStateDebugPart(part); }).join(' ');
    try {
      if (typeof _logFn === 'function') {
        _logFn('[state-save] ' + message);
      } else if (typeof console !== 'undefined' && typeof console.debug === 'function') {
        console.debug('[state-save]', message);
      }
    } catch (err) {
      if (typeof console !== 'undefined' && typeof console.debug === 'function') {
        console.debug('[state-save]', message);
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Local state loading
  // ---------------------------------------------------------------------------

  function loadLocalViewerState(localStateKey) {
    if (typeof window === 'undefined' || !window.localStorage) {
      return null;
    }
    try {
      var raw = window.localStorage.getItem(localStateKey);
      if (!raw) {
        return null;
      }
      var parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== 'object') {
        return null;
      }
      delete parsed.imageVisible;
      delete parsed.maskVisible;
      return parsed;
    } catch (_) {
      return null;
    }
  }

  // ---------------------------------------------------------------------------
  // Saving
  // ---------------------------------------------------------------------------

  var SAVE_DELAY_MS = 600;       // after the last change
  var RETRY_DELAY_MS = 5000;     // doubled after every further failure
  var MAX_RETRY_DELAY_MS = 60000;
  var UNSAVED = 'unsaved-edits';  // the notice

  var _saveTimer = null;
  var _saves = Promise.resolve();  // one request at a time
  var _changes = 0;                // changes made so far
  var _savedChanges = 0;           // how many of them the server has
  var _failures = 0;               // saves that failed since the last good one
  var _leave = null;               // leaves the image, while the user is asked about that
  var _isRestoringState = false;

  // Callbacks supplied via init()
  var _collectViewerState = null;
  var _getLocalStateKey = null;
  var _getSessionId = null;
  var _getCurrentImagePath = null;
  var _getImageName = null;

  function getStateDirtySeq() {
    return _changes;
  }

  function isStateDirty() {
    return _changes !== _savedChanges;
  }

  function isRestoringState() {
    return _isRestoringState;
  }

  function setRestoringState(value) {
    _isRestoringState = Boolean(value);
  }

  function resetSaveState() {
    clearTimeout(_saveTimer);
    _changes = 0;
    settle(0);
  }

  // The server has the first `changes` changes, or they no longer matter.
  function settle(changes) {
    _savedChanges = changes;
    _failures = 0;
    _leave = null;
    global.ViewerNotice.hide(UNSAVED);
  }

  function scheduleStateSave() {
    if (_isRestoringState) {
      stateDebugLog('skip schedule (restoring)');
      return;
    }
    _changes += 1;
    stateDebugLog('schedule', { seq: _changes });
    startSaveTimer(SAVE_DELAY_MS);
  }

  function startSaveTimer(delay) {
    clearTimeout(_saveTimer);
    _saveTimer = setTimeout(saveNow, delay);
  }

  // Save where nobody waits for the outcome. The notice tells about a failure.
  function saveNow() {
    saveViewerState().catch(function () {});
  }

  // Resolves once the server has every change made so far, rejects if it does not take them.
  function saveViewerState() {
    clearTimeout(_saveTimer);
    _saves = _saves.catch(function () {}).then(sendChanges);
    return _saves;
  }

  async function sendChanges() {
    const changes = _changes;
    if (changes === _savedChanges) return;
    stateDebugLog('save start', { seq: changes });
    try {
      const viewerState = _collectViewerState();
      // the browser's own copy, if the state fits into it
      try {
        global.localStorage.setItem(_getLocalStateKey(), JSON.stringify(viewerState));
      } catch (_) {
        /* ignore */
      }
      const sessionId = _getSessionId();
      if (sessionId) {
        await post('/api/save_state', { sessionId, imagePath: _getCurrentImagePath(), viewerState });
      }
    } catch (err) {
      stateDebugLog('save failed', { seq: changes, reason: err.message });
      _failures += 1;
      showUnsaved(err.message);
      if (err.mayPass) {
        startSaveTimer(Math.min(RETRY_DELAY_MS * 2 ** (_failures - 1), MAX_RETRY_DELAY_MS));
      }
      throw err;
    }
    stateDebugLog('saved', { seq: changes });
    settle(changes);
  }

  // POST to the API. The error of a failed request says why in words for the user,
  // and mayPass whether the same request can work later.
  async function post(url, body) {
    let response;
    try {
      response = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
    } catch (_) {
      throw Object.assign(new Error('the viewer server does not answer'), { mayPass: true });
    }
    if (response.ok) return;
    const answer = await response.json().catch(() => ({}));
    throw Object.assign(new Error(answer.error || `HTTP ${response.status}`), { mayPass: response.status >= 500 });
  }

  function showUnsaved(reason) {
    const actions = [{ label: 'Try again', onClick: saveNow }];
    if (_leave) actions.push({ label: 'Leave anyway', onClick: leaveAnyway });
    global.ViewerNotice.show(UNSAVED, `Your edits to ${_getImageName()} are not saved (${reason}).`, { actions });
  }

  // Save before another image replaces this one. Resolves to whether it may. If the
  // save fails, the notice also offers to leave without it, by calling leave().
  async function saveBeforeLeaving(leave) {
    try {
      while (isStateDirty()) await saveViewerState();   // a stroke can be made meanwhile
      return true;
    } catch (err) {
      _leave = leave;
      showUnsaved(err.message);
      return false;
    }
  }

  function leaveAnyway() {
    const leave = _leave;
    clearTimeout(_saveTimer);
    settle(_changes);
    leave();
  }

  // ---------------------------------------------------------------------------
  // Init
  // ---------------------------------------------------------------------------

  function init(opts) {
    if (!opts) { opts = {}; }
    _debugStateSaveFlag = Boolean(opts.debugStateSave);
    _logFn = typeof opts.log === 'function' ? opts.log : null;
    _collectViewerState = typeof opts.collectViewerState === 'function' ? opts.collectViewerState : null;
    _getLocalStateKey = typeof opts.getLocalStateKey === 'function' ? opts.getLocalStateKey : null;
    _getSessionId = typeof opts.getSessionId === 'function' ? opts.getSessionId : null;
    _getCurrentImagePath = typeof opts.getCurrentImagePath === 'function' ? opts.getCurrentImagePath : null;
    _getImageName = typeof opts.getImageName === 'function' ? opts.getImageName : null;
  }

  // ---------------------------------------------------------------------------
  // Public API
  // ---------------------------------------------------------------------------

  var api = {
    // Init
    init: init,

    // Binary encoding/decoding
    base64FromUint8: base64FromUint8,
    decodeBase64ToUint8: decodeBase64ToUint8,
    base64FromUint32: base64FromUint32,
    uint32FromBase64: uint32FromBase64,
    base64FromUint8Array: base64FromUint8Array,

    // History serialization
    encodeHistoryField: encodeHistoryField,
    decodeHistoryField: decodeHistoryField,

    // Debug logging
    stateDebugEnabled: stateDebugEnabled,
    stateDebugLog: stateDebugLog,

    // Local state
    loadLocalViewerState: loadLocalViewerState,

    // Save scheduling
    scheduleStateSave: scheduleStateSave,
    saveViewerState: saveViewerState,
    saveBeforeLeaving: saveBeforeLeaving,
    getStateDirtySeq: getStateDirtySeq,
    isStateDirty: isStateDirty,
    isRestoringState: isRestoringState,
    setRestoringState: setRestoringState,
    resetSaveState: resetSaveState,
  };

  global.ViewerState = api;
})(window);
