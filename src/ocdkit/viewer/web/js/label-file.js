/* label-file.js: the Save button writes the cell labels to a file.
 *
 * ViewerLabelFile.save({ image, url, labels, size, file, again }) sends the labels to `url`, or
 * nothing for a volume, whose labels are on the server. `size` is [width, height] of the
 * labels. The server puts the file beside the image. Where it cannot, it sends the file back, and the browser downloads it.
 * A notice says how many cells are in which file (in which folder, when the pointer is on
 * it), or why there is none, and then offers to try `again` (by default with the same labels).
 *
 * `file` is { version }, the label file of a 2D image as the page knows it. If the file was
 * changed since, the server does not save, and the notice offers to do so anyway.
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
  let saves = Promise.resolve();   // one at a time: each needs the version that the last one made

  function save(request) {
    saves = saves.then(() => send(request));
    return saves;
  }

  async function send(request) {
    const { image, labels, size, file } = request;
    const known = file && typeof file.version === 'string';
    const url = known ? `${request.url}&base=${encodeURIComponent(file.version)}` : request.url;
    clearTimeout(hideTimer);
    try {
      const answer = await server.call({ method: 'POST', url, image, labels, size });
      if (known && answer.version) file.version = answer.version;
      const what = `${answer.cells.toLocaleString('en-US')} ${answer.cells === 1 ? 'cell' : 'cells'}`;
      if (answer.tiff) {
        download(answer);
        tell(`${answer.reason ? `${answer.reason} ` : ''}Downloaded ${what} as ${answer.name}.`);
      } else {
        tell(`Saved ${what} to ${answer.path.split(/[\\/]/).pop()}.`, answer.path);
      }
    } catch (err) {
      if (err.message === 'unknown session') global.__viewerShowSessionLost();
      if (err.status === 409 && err.detail && err.detail.version) {
        const saveAnyway = () => {
          file.version = err.detail.version;
          save(request);
        };
        failed({ ...request, again: saveAnyway, label: 'Save anyway' }, err.message);
        return;
      }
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
    const bytes = typeof tiff === 'string' ? global.ViewerState.decodeBase64ToUint8(tiff) : tiff;
    link.href = URL.createObjectURL(new Blob([bytes], { type: 'image/tiff' }));
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 60000);   // the browser reads it later
  }

  global.ViewerLabelFile = { save, failed, settled };
})(window);
