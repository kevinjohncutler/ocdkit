/* session-guard.js — tell the user when the viewer server lost this page's session.
 *
 * Sessions live in the server's memory, so after the server restarts (relaunch,
 * crash, code reload) an open page keeps a session id the server no longer
 * knows. Every API call then fails with 404 {"error": "unknown session"} and the
 * page silently stops responding: slices don't change, axis switches do
 * nothing. This watches API responses for that error and shows a notice with a
 * reload button (reloading creates a new session and restores the view state,
 * which lives in the browser). Loaded before app.js so it sees every request.
 *
 * An image that the browser sent is gone after a restart, so the reloaded page shows
 * the sample image. The same notice then says that the file must be chosen again. A file
 * in a folder of the server can be gone as well, but its edits belong to that folder.
 *
 * window.__viewerCheckSession(url) re-requests a URL (e.g. a slice <img> that
 * failed to load, which fetch never saw) so a lost session is detected there too.
 * window.__viewerShowSessionLost() is for requests made in a worker.
 */
(function () {
  'use strict';
  if (typeof window === 'undefined' || !window.fetch) return;
  const NOTICE = 'session-lost';
  let shown = false;

  function showLost() {
    if (shown) return;
    shown = true;
    window.ViewerNotice.show(NOTICE,
      'The viewer server restarted, so this page lost its session. Reload to continue.',
      { actions: [{ label: 'Reload', onClick: function () { location.reload(); } }] });
    if (window.ViewerLabelFile) window.ViewerLabelFile.settled();   // (no save can work any more)
  }

  // The notice for the image `lost`, or none without one, as after another image was opened.
  function showLostImage(lost) {
    if (shown) return;                      // (the page needs its session first)
    window.ViewerNotice.hide(NOTICE);
    if (!lost) return;
    const actions = [{ label: 'Dismiss', onClick: function () { window.ViewerNotice.hide(NOTICE); } }];
    let text = 'The viewer server could not open ' + lost.name + ' again. ';
    if (lost.upload) {
      text += 'Choose the file once more to go on: the edits saved on it come back with it.';
      actions.unshift({ label: 'Choose file', onClick: function () { window.ViewerFileNav.selectImageFile(); } });
    } else {
      text += 'Check that it is still in its folder. The edits saved on it are kept for the file there.';
    }
    window.ViewerNotice.show(NOTICE, text, { actions });
  }

  function inspect(resp) {
    if (resp && resp.status === 404) {
      resp.clone().json().then(function (j) {
        if (j && j.error === 'unknown session') showLost();
      }).catch(function () {});
    }
    return resp;
  }

  const origFetch = window.fetch.bind(window);
  window.fetch = function (input, init) {
    const url = typeof input === 'string' ? input : (input && input.url) || '';
    const p = origFetch(input, init);
    return url.indexOf('/api/') >= 0 ? p.then(inspect) : p;
  };

  window.__viewerCheckSession = function (url) {
    if (shown || !url) return;
    window.fetch(url).catch(function () {});
  };
  window.__viewerSessionLost = function () { return shown; };
  window.__viewerShowSessionLost = showLost;
  window.__viewerShowLostImage = showLostImage;
})();
