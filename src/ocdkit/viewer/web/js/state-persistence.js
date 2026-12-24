/**
 * ViewerState: what is saved for each image, base64 helpers, and debug logging.
 *
 * Exports to window.ViewerState following the existing IIFE + classic script pattern.
 * No ES modules — PyWebView breaks with type="module".
 */
(function (global) {
  'use strict';

  // ---------------------------------------------------------------------------
  // Base64 helpers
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

  function uint32FromBase64(encoded) {
    return new Uint32Array(decodeBase64ToUint8(encoded).buffer);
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
  // A copy of them goes along with the labels, for a browser that does not have any.

  var SAVE_DELAY_MS = 600;       // after the last change
  var RETRY_DELAY_MS = 5000;     // doubled after every further failure
  var MAX_RETRY_DELAY_MS = 60000;
  var UNSAVED = 'unsaved-edits';        // notices
  var UNREADABLE = 'unreadable-edits';
  var PAGE = randomId();                // tells this page from other windows

  var _server = global.ViewerWorker.at('/static/js/state-worker.js');  // makes the requests

  var _image = { ready: false };   // see openImage()
  var _saveTimer = null;
  var _settingsTimer = null;
  var _saves = Promise.resolve();  // one request at a time
  var _changes = 0;                // changes made so far
  var _savedChanges = 0;           // how many of them the server has
  var _failures = 0;               // saves that failed since the last good one
  var _leave = null;               // leaves the image, while the user is asked about that

  // Callbacks supplied via init()
  var _collectLabels = null;
  var _collectSettings = null;
  var _reopenImage = null;

  function randomId() {
    return Math.random().toString(36).slice(2, 14);
  }

  // Another image is shown: { name, width, height, localKey }, and { key, exists } if its
  // labels can be saved. `saved` resolves to its saved state or null. Nothing is saved
  // until ready() is called, because the labels on the page are still others.
  function openImage(image) {
    stopTimers();
    _image = image;
    image.ready = false;
    if (image.key) _server.start();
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
    image.page = PAGE;
    const local = loadLocalViewerState(image.localKey);
    try {
      if (image.exists) {
        const { revision, state } = await _server.call({ method: 'GET', url: `/api/state/${image.key}` });
        const { settings, labels } = state;
        if (!fits(labels, image)) {
          throw new Error(`they are for an image of ${labels.width} x ${labels.height} pixels`);
        }
        image.revision = revision;
        return { ...(local && local.timestamp >= settings.timestamp ? local : settings), ...labels };
      }
      if (image.key && local && local.mask && hasEdits(local)) {
        const labels = decodeLabels(local);
        image.onlyInBrowser = fits(labels, image);
        if (image.onlyInBrowser) return { ...local, ...labels };
      }
    } catch (err) {
      if (err.status !== 404) showUnreadable(image, err);
    }
    if (local) delete local.mask;
    return local;
  }

  function fits(labels, image) {
    return labels.width === image.width && labels.height === image.height
      && labels.mask.length === image.width * image.height;
  }

  // Earlier versions also kept the empty mask of an image that was only looked at. Saved as
  // edits, it would hide a mask file that was made since.
  function hasEdits({ maskHasNonZero, undoStack, redoStack }) {
    return Boolean(maskHasNonZero || (undoStack && undoStack.length) || (redoStack && redoStack.length));
  }

  // Earlier versions kept the labels of small images in localStorage as base64, and nowhere else.
  function decodeLabels(local) {
    const steps = function (stack) {
      return (stack || []).map(function (step) {
        const after = uint32FromBase64(step.after);
        // A reload filled the list up with zeros. That of a step on the whole image was empty.
        const indices = uint32FromBase64(step.indices).slice(0, after.length);
        const isList = indices.length > 0 && indices[0] !== indices[1];
        const before = uint32FromBase64(step.before);
        return isList ? { indices, before, after } : global.ViewerHistory.diff(before, after);
      });
    };
    const { encoded, ...graph } = local.affinityGraph || {};
    return {
      width: local.width,
      height: local.height,
      mask: uint32FromBase64(local.mask),
      nColorInstanceMask: local.nColorInstanceMask ? uint32FromBase64(local.nColorInstanceMask) : null,
      undoStack: steps(local.undoStack),
      redoStack: steps(local.redoStack),
      affinityGraph: encoded ? { ...graph, values: decodeBase64ToUint8(encoded) } : null,
    };
  }

  function loadLocalViewerState(localKey) {
    try {
      const parsed = JSON.parse(global.localStorage.getItem(localKey));
      return parsed && typeof parsed === 'object' ? parsed : null;
    } catch (_) {
      return null;
    }
  }

  // The page goes on without the saved edits. With revision 0 and as a page that has saved
  // nothing yet, a save from here cannot replace them unasked, not even this page's own.
  function showUnreadable(image, err) {
    image.revision = 0;
    image.page = randomId();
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

  // The labels have changed.
  function scheduleStateSave() {
    if (!_image.ready) return;
    if (!_image.key) {   // a volume, whose labels are saved by volume-mode.js
      scheduleSettingsSave();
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

  function stopTimers() {
    clearTimeout(_saveTimer);
    clearTimeout(_settingsTimer);
    _settingsTimer = null;
  }

  // The view, a slider, or a tool has changed, but no label.
  function scheduleSettingsSave() {
    if (!_image.ready) return;
    clearTimeout(_settingsTimer);
    _settingsTimer = setTimeout(saveSettings, SAVE_DELAY_MS);
  }

  function saveSettings() {
    clearTimeout(_settingsTimer);
    _settingsTimer = null;
    if (_image.onlyInBrowser) return;   // this would replace its labels
    try {
      global.localStorage.setItem(_image.localKey, JSON.stringify(_collectSettings()));
    } catch (_) {
      /* the page starts with the default settings next time */
    }
  }

  function flushSettings() {
    if (_settingsTimer !== null) saveSettings();
  }

  // Save what waits for a timer, where nobody waits for the outcome. The notice tells about
  // a failure.
  function saveNow() {
    flushSettings();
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
      const query = new URLSearchParams({ base: image.revision, page: image.page });
      const state = { settings: _collectSettings(), labels: _collectLabels() };
      const { revision } = await _server.call({ method: 'PUT', url: `/api/state/${image.key}?${query}`, state });
      image.revision = revision;
      image.onlyInBrowser = false;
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
    if (image !== _image) return;
    settle(changes);
    saveSettings();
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
      flushSettings();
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
    stopTimers();
    await _saves.catch(function () {});  // a save under way would bring them back
    if (image.key) await _server.call({ method: 'DELETE', url: `/api/state/${image.key}` });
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
    _collectLabels = opts.collectLabels;
    _collectSettings = opts.collectSettings;
    _reopenImage = opts.reopenImage;
  }

  // ---------------------------------------------------------------------------
  // Public API
  // ---------------------------------------------------------------------------

  var api = {
    // Init
    init: init,

    // Base64
    base64FromUint8: base64FromUint8,
    decodeBase64ToUint8: decodeBase64ToUint8,
    uint32FromBase64: uint32FromBase64,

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
    scheduleSettingsSave: scheduleSettingsSave,
    saveNow: saveNow,
    saveViewerState: saveViewerState,
    saveBeforeLeaving: saveBeforeLeaving,
    isStateDirty: isStateDirty,
  };

  global.ViewerState = api;
})(window);
