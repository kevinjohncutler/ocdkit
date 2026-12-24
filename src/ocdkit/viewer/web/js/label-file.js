/* label-file.js: the Save button writes the cell labels to a file.
 *
 * ViewerLabelFile.save({ image, url, labels, again }) sends the labels to `url`, or
 * nothing for a volume, whose labels are on the server. The server puts the file beside
 * the image. Where it cannot, it sends the file back, and the browser downloads it.
 * A notice says how many cells are in which file (in which folder, when the pointer is on
 * it), or why there is none, and then offers to try `again` (by default with the same labels).
 *
 * The server also writes the labels of a volume by itself. failed({ image, again, label }, reason)
 * tells that this did not work, and settled() that it did: a page has one label file, so it
 * has one notice about it. `label` is the text of the button for `again`.
 */
(function initViewerLabelFile(global) {
  'use strict';

  const NOTICE = 'label-file';
  const SHOWN_MS = 6000;
  const server = global.ViewerWorker.at('/static/js/state-worker.js');
  let hideTimer = 0;
  let failing = false;

  async function save(request) {
    const { url, labels } = request;
    clearTimeout(hideTimer);
    try {
      const answer = await server.call({ method: 'POST', url, labels });
      const what = `${answer.cells.toLocaleString('en-US')} ${answer.cells === 1 ? 'cell' : 'cells'}`;
      if (answer.tiff) {
        download(answer);
        tell(`${answer.reason} Downloaded ${what} as ${answer.name}.`);
      } else {
        tell(`Saved ${what} to ${answer.path.split(/[\\/]/).pop()}.`, answer.path);
      }
    } catch (err) {
      if (err.message === 'unknown session') global.__viewerShowSessionLost();
      failed(request, typeof err.detail === 'string' ? err.detail : err.message);
    }
  }

  function failed(request, reason) {
    hide();
    if (global.__viewerSessionLost()) return;   // (that notice says what to do)
    failing = true;
    const { image, again = () => save(request), label = 'Try again' } = request;
    global.ViewerNotice.show(NOTICE, `The cells of ${image} are not saved to a file (${reason}).`, {
      actions: [
        { label, onClick: again },
        { label: 'Dismiss', onClick: hide },
      ],
    });
  }

  function settled() {
    if (failing) hide();
  }

  function tell(text, title) {
    clearTimeout(hideTimer);
    failing = false;
    global.ViewerNotice.show(NOTICE, text, { title });
    hideTimer = setTimeout(hide, SHOWN_MS);
  }

  function hide() {
    clearTimeout(hideTimer);
    failing = false;
    global.ViewerNotice.hide(NOTICE);
  }

  function download({ name, tiff }) {
    const link = document.createElement('a');
    const bytes = global.ViewerState.decodeBase64ToUint8(tiff);
    link.href = URL.createObjectURL(new Blob([bytes], { type: 'image/tiff' }));
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 60000);   // the browser reads it later
  }

  global.ViewerLabelFile = { save, failed, settled };
})(window);
