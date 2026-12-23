// The requests for the saved edits of an image, for js/state-persistence.js, and for its
// label file, for js/label-file.js. In this thread
// because packing the labels of a large image takes long enough to interrupt a brush stroke,
// and because a save goes on here while the browser asks whether to leave the page.
import './state-codec.js';

const { pack, unpack } = self.ViewerStateCodec;

self.onmessage = async ({ data: { id, method, url, state, labels } }) => {
  try {
    const parts = state ? pack(state) : labels && [labels];
    const response = await request(url, { method, body: parts && await compress(new Blob(parts)) });
    const answer = method === 'GET'
      ? { revision: Number(response.headers.get('X-Revision')), state: unpack(await response.arrayBuffer()) }
      : await response.json();
    self.postMessage({ ...answer, id });
  } catch (err) {
    self.postMessage({ id, error: err.message, status: err.status, detail: err.detail, mayPass: err.mayPass });
  }
};

// Labels become about 70 times smaller. The server tells the browser to undo this. A browser
// without CompressionStream sends more, and any browser can load what it has sent.
function compress(blob) {
  if (typeof CompressionStream === 'undefined') return blob;
  return new Response(blob.stream().pipeThrough(new CompressionStream('gzip'))).blob();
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
  const answer = await response.json().catch(() => ({}));
  throw Object.assign(new Error(answer.error || `HTTP ${status}`), { status, detail: answer.detail, mayPass: status >= 500 });
}
