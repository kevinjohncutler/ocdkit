/* label-file.js: the Save button writes the cell labels to a file.
 *
 * ViewerLabelFile.save({ image, url, labels, cells }) sends the labels to `url`, or
 * nothing for a volume, whose labels are on the server. The server puts the file beside
 * the image. Where it cannot, it sends the file back, and the browser downloads it.
 * A notice says how many cells are in which file, or why there is none. `cells` is
 * their number, if the server does not count them.
 */
(function initViewerLabelFile(global) {
  'use strict';

  const NOTICE = 'label-file';
  const SHOWN_MS = 6000;
  const server = global.ViewerWorker.at('/static/js/state-worker.js');
  let hideTimer = 0;

  async function save(request) {
    const { image, url, labels, cells } = request;
    clearTimeout(hideTimer);
    try {
      const answer = await server.call({ method: 'POST', url, labels });
      const count = answer.cells ?? cells;
      const what = `${count.toLocaleString('en-US')} ${count === 1 ? 'cell' : 'cells'}`;
      if (answer.tiff) {
        download(answer);
        tell(`${answer.reason} Downloaded ${what} as ${answer.name}.`);
      } else {
        tell(`Saved ${what} to ${answer.path.split(/[\\/]/).pop()}.`);
      }
    } catch (err) {
      clearTimeout(hideTimer);
      const reason = typeof err.detail === 'string' ? err.detail : err.message;
      global.ViewerNotice.show(NOTICE, `The cells of ${image} are not saved to a file (${reason}).`, {
        actions: [
          { label: 'Try again', onClick: () => save(request) },
          { label: 'Dismiss', onClick: () => global.ViewerNotice.hide(NOTICE) },
        ],
      });
    }
  }

  function tell(text) {
    clearTimeout(hideTimer);
    global.ViewerNotice.show(NOTICE, text);
    hideTimer = setTimeout(() => global.ViewerNotice.hide(NOTICE), SHOWN_MS);
  }

  function download({ name, tiff }) {
    const link = document.createElement('a');
    const bytes = global.ViewerState.decodeBase64ToUint8(tiff);
    link.href = URL.createObjectURL(new Blob([bytes], { type: 'image/tiff' }));
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 60000);   // the browser reads it later
  }

  global.ViewerLabelFile = { save };
})(window);
