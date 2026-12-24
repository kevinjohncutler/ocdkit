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
 * window.__viewerCheckSession(url) re-requests a URL (e.g. a slice <img> that
 * failed to load, which fetch never saw) so a lost session is detected there too.
 * window.__viewerShowSessionLost() is for requests made in a worker.
 */
(function () {
  'use strict';
  if (typeof window === 'undefined' || !window.fetch) return;
  let shown = false;

  function showLost() {
    if (shown) return;
    shown = true;
    window.ViewerNotice.show('session-lost',
      'The viewer server restarted, so this page lost its session. Reload to continue.',
      { actions: [{ label: 'Reload', onClick: function () { location.reload(); } }] });
    if (window.ViewerLabelFile) window.ViewerLabelFile.settled();   // (no save can work any more)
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
})();
