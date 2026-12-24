/* notice.js: messages at the top of the page that stay until they are settled.
 *
 *   ViewerNotice.show('save', 'Your edits are not saved.',
 *                     { actions: [{ label: 'Try again', onClick: retry }], title: 'more, on hover' });
 *   ViewerNotice.hide('save');
 *
 * Showing an id again replaces its message. Loaded first, so that every other
 * script can report a problem.
 */
(function initViewerNotice(global) {
  'use strict';

  const notices = new Map();  // id -> element
  let stack = null;

  function show(id, text, { actions = [], title = '' } = {}) {
    hide(id);
    if (!stack) {
      stack = document.createElement('div');
      stack.className = 'viewer-notices';
      (document.body || document.documentElement).appendChild(stack);
    }
    const notice = document.createElement('div');
    notice.className = 'viewer-notice';
    notice.dataset.notice = id;
    notice.setAttribute('role', 'alert');
    const message = document.createElement('span');
    message.textContent = text;
    if (title) message.title = title;
    notice.appendChild(message);
    actions.forEach(({ label, onClick }) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'omni-confirm-button';
      button.textContent = label;
      button.addEventListener('click', onClick);
      notice.appendChild(button);
    });
    stack.appendChild(notice);
    notices.set(id, notice);
  }

  function hide(id) {
    const notice = notices.get(id);
    if (!notice) return;
    notice.remove();
    notices.delete(id);
  }

  global.ViewerNotice = { show, hide };
})(typeof window !== 'undefined' ? window : globalThis);
