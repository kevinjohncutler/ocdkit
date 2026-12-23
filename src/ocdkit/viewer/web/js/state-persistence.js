/**
 * ViewerState: what is saved for each image, binary encoding helpers, and debug logging.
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
  // The image on screen and what is saved for it
  // ---------------------------------------------------------------------------
  //
  // The labels, with the steps to undo, are on the server, under a key from the page config.
  // Their revision tells which save this page has started from, so that it never replaces
  // edits of another window. The settings (view, sliders, and tools) are in localStorage.

  var SAVE_DELAY_MS = 600;       // after the last change
  var RETRY_DELAY_MS = 5000;     // doubled after every further failure
  var MAX_RETRY_DELAY_MS = 60000;
  var UNSAVED = 'unsaved-edits';        // notices
  var UNREADABLE = 'unreadable-edits';
  var PAGE = Math.random().toString(36).slice(2, 14);  // tells this page from other windows

  var _image = { ready: false };   // see openImage()
  var _saveTimer = null;
  var _saves = Promise.resolve();  // one request at a time
  var _changes = 0;                // changes made so far
  var _savedChanges = 0;           // how many of them the server has
  var _failures = 0;               // saves that failed since the last good one
  var _leave = null;               // leaves the image, while the user is asked about that

  // Callbacks supplied via init()
  var _collectState = null;
  var _reopenImage = null;

  // Another image is shown: { name, width, height, localKey }, and { key, exists } if its
  // labels can be saved. `saved` resolves to its saved state or null. Nothing is saved
  // until ready() is called, because the labels on the page are still others.
  function openImage(image) {
    clearTimeout(_saveTimer);
    _image = image;
    image.ready = false;
    settle(_changes);
    return {
      saved: loadSaved(image),
      isCurrent: function () { return image === _image; },
      unreadable: function (err) { showUnreadable(image, err); },
      ready: function () {
        image.ready = true;
        if (image.onlyInBrowser && image === _image) scheduleStateSave();
      },
    };
  }

  async function loadSaved(image) {
    image.revision = 0;
    const local = loadLocalViewerState(image.localKey);
    if (image.exists) {
      try {
        const response = await request(`/api/state/${image.key}`);
        const { settings, labels } = await response.json();
        if (!fits(labels, image)) {
          throw new Error(`they are for an image of ${labels.width} x ${labels.height} pixels`);
        }
        image.revision = Number(response.headers.get('X-Revision'));
        return { ...(local && local.timestamp >= settings.timestamp ? local : settings), ...labels };
      } catch (err) {
        if (err.status !== 404) showUnreadable(image, err);
      }
    }
    if (local && local.mask) {
      // Earlier versions kept the labels of small images here, and nowhere else.
      if (image.key && fits(local, image)) image.onlyInBrowser = true;
      else delete local.mask;
    }
    return local;
  }

  function fits(labels, image) {
    return labels.width === image.width && labels.height === image.height;
  }

  function loadLocalViewerState(localKey) {
    try {
      const parsed = JSON.parse(global.localStorage.getItem(localKey));
      return parsed && typeof parsed === 'object' ? parsed : null;
    } catch (_) {
      return null;
    }
  }

  // The page goes on without the saved edits. With revision 0, a save from here cannot
  // replace them unasked.
  function showUnreadable(image, err) {
    image.revision = 0;
    if (image !== _image) return;
    global.ViewerNotice.show(UNREADABLE, `The saved edits of ${image.name} could not be loaded (${err.message}).`, {
      actions: [
        { label: 'Try again', onClick: function () { _reopenImage(); } },
        { label: 'Dismiss', onClick: function () { global.ViewerNotice.hide(UNREADABLE); } },
      ],
    });
  }

  function isStateDirty() {
    return _changes !== _savedChanges;
  }

  // The first `changes` changes are saved, or they no longer matter.
  function settle(changes) {
    _savedChanges = changes;
    _failures = 0;
    _leave = null;
    global.ViewerNotice.hide(UNSAVED);
    global.ViewerNotice.hide(UNREADABLE);
  }

  function scheduleStateSave() {
    if (!_image.ready) return;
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

  // Resolves once every change made so far is saved, rejects if the server does not take them.
  function saveViewerState() {
    clearTimeout(_saveTimer);
    _saves = _saves.catch(function () {}).then(sendChanges);
    return _saves;
  }

  async function sendChanges() {
    const image = _image;
    const changes = _changes;
    if (changes === _savedChanges) return;
    stateDebugLog('save start', { seq: changes });
    try {
      const { settings, labels } = _collectState();
      if (image.key) await putLabels(image, { settings, labels });
      saveSettings(image, settings);   // last: it replaces the labels of an earlier version
    } catch (err) {
      stateDebugLog('save failed', { seq: changes, reason: err.message });
      if (image !== _image) return;    // the user has left these edits behind
      _failures += 1;
      showUnsaved(err);
      if (err.mayPass) {
        startSaveTimer(Math.min(RETRY_DELAY_MS * 2 ** (_failures - 1), MAX_RETRY_DELAY_MS));
      }
      throw err;
    }
    stateDebugLog('saved', { seq: changes });
    if (image === _image) settle(changes);
  }

  async function putLabels(image, state) {
    const query = new URLSearchParams({ base: image.revision, page: PAGE });
    const response = await request(`/api/state/${image.key}?${query}`, { method: 'PUT', body: JSON.stringify(state) });
    image.revision = (await response.json()).revision;
  }

  function saveSettings(image, settings) {
    try {
      global.localStorage.setItem(image.localKey, JSON.stringify(settings));
    } catch (_) {
      /* the page starts with the default settings next time */
    }
  }

  // The error of a failed request says why in words for the user, and mayPass whether the
  // same request can work later.
  async function request(url, options) {
    let response;
    try {
      response = await fetch(url, options);
    } catch (_) {
      throw Object.assign(new Error('the viewer server does not answer'), { mayPass: true });
    }
    if (response.ok) return response;
    const { status } = response;
    const answer = await response.json().catch(function () { return {}; });
    throw Object.assign(new Error(answer.error || `HTTP ${status}`), { status, detail: answer.detail, mayPass: status >= 500 });
  }

  function showUnsaved(err) {
    const image = _image;
    const actions = err.status !== 409
      ? [{ label: 'Try again', onClick: saveNow }]
      : [
        { label: 'Reload', onClick: function () { settle(_changes); _reopenImage(); } },
        { label: 'Keep mine', onClick: function () { image.revision = err.detail.revision; saveNow(); } },
      ];
    if (_leave) actions.push({ label: 'Leave anyway', onClick: leaveAnyway });
    global.ViewerNotice.show(UNSAVED, `Your edits to ${image.name} are not saved (${err.message}).`, { actions });
  }

  // Save before another image replaces this one. Resolves to whether it may. If the
  // save fails, the notice also offers to leave without it, by calling leave().
  async function saveBeforeLeaving(leave) {
    try {
      while (isStateDirty()) await saveViewerState();   // a stroke can be made meanwhile
      return true;
    } catch (err) {
      _leave = leave;
      showUnsaved(err);
      return false;
    }
  }

  function leaveAnyway() {
    const leave = _leave;
    clearTimeout(_saveTimer);
    settle(_changes);
    leave();
  }

  // Delete the saved labels and settings of this image. The page has to be loaded again
  // afterward, since it still shows them.
  async function clearSaved() {
    const image = _image;
    clearTimeout(_saveTimer);
    await _saves.catch(function () {});  // a save under way would bring them back
    if (image.key) await request(`/api/state/${image.key}`, { method: 'DELETE' });
    try {
      global.localStorage.removeItem(image.localKey);
    } catch (_) {
      /* then no settings were saved there either */
    }
    image.ready = false;
    settle(_changes);
  }

  // ---------------------------------------------------------------------------
  // Init
  // ---------------------------------------------------------------------------

  function init(opts) {
    _debugStateSaveFlag = Boolean(opts.debugStateSave);
    _logFn = typeof opts.log === 'function' ? opts.log : null;
    _collectState = opts.collectState;
    _reopenImage = opts.reopenImage;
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

    // Saved state of the image on screen
    openImage: openImage,
    isReady: function () { return _image.ready; },
    loadLocalViewerState: loadLocalViewerState,
    clearSaved: clearSaved,

    // Save scheduling
    scheduleStateSave: scheduleStateSave,
    saveViewerState: saveViewerState,
    saveBeforeLeaving: saveBeforeLeaving,
    isStateDirty: isStateDirty,
  };

  global.ViewerState = api;
})(window);
