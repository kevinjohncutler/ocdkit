/* local-server.js: the viewer without a server, as one page (assets.py, static_page).
 *
 * Answers the requests that the viewer makes to its server, from this page: images are read
 * by image-file.js, and the images and the edits on them are kept in the browser's database.
 * Nothing leaves the device. What needs the server (3D stacks, segmentation) is refused, with
 * a reason. The viewer's own files are the same as with the server. They run last, once the
 * image that was open the last time is ready.
 */
(function initViewerLocal(global) {
  'use strict';

  const FILES = JSON.parse(document.getElementById('viewerFiles').textContent);
  const SHOWN = 'VIEWER_LOCAL_IMAGE', FOLDED = 'VIEWER_LOCAL_PANES', PLACES = 'VIEWER_LOCAL_PANE_PLACES';
  const KEPT_IMAGES = 30;             // copies of image files. The edits on an image are kept for good.
  const NOTICE = 'local-image';
  const SAMPLE = 'Sample Image';
  let list = [];                      // { key, name, added, size } of the images here, oldest first
  let shown = null;                   // { key, name, width, height, isRgb, url, raw, range }

  // ------------------------------------------------------------------ the database

  let opening = null;
  function database() {
    opening = opening || new Promise((resolve, reject) => {
      const request = indexedDB.open('ocdkit-viewer', 1);
      request.onupgradeneeded = () => {
        request.result.createObjectStore('images', { keyPath: 'key' });
        request.result.createObjectStore('files');
        request.result.createObjectStore('edits');
      };
      request.onsuccess = () => {
        request.result.onclose = () => { opening = null; };
        request.result.onversionchange = () => { request.result.close(); opening = null; };
        resolve(request.result);
      };
      request.onerror = () => reject(request.error);
    });
    opening.catch(() => { opening = null; });
    return opening;
  }

  // work(transaction, answer) puts what it finds into answer.value. All of it happens or none.
  async function transact(stores, mode, work) {
    for (let attempt = 0; ; attempt += 1) {
      try {
        const db = await database();
        return await new Promise((resolve, reject) => {
          const transaction = db.transaction(stores, mode), answer = {};
          transaction.oncomplete = () => resolve(answer.value);
          transaction.onabort = () => reject(answer.error || transaction.error || new Error('the database has stopped'));
          work(transaction, answer);
        });
      } catch (err) {
        // (iOS ends the connection of an app that was in the background for a while)
        if (attempt || !['InvalidStateError', 'UnknownError'].includes(err.name)) throw err;
        opening = null;
      }
    }
  }
  const get = (store, key) => transact(store, 'readonly', (t, answer) => {
    t.objectStore(store).get(key).onsuccess = (evt) => { answer.value = evt.target.result; };
  });

  // ------------------------------------------------------------------ images

  // Names an image by its content, so that its edits come back when it is opened again.
  function contentKey(buffer) {
    const words = new Uint32Array(buffer, 0, buffer.byteLength >> 2), rest = new Uint8Array(buffer, words.byteLength);
    let a = 0xdeadbeef, b = 0x41c6ce57;
    const add = (value) => {
      a = Math.imul(a ^ value, 2654435761);
      a ^= a >>> 15;
      b = Math.imul(b ^ value, 1597334677);
      b ^= b >>> 13;
    };
    words.forEach(add);
    rest.forEach(add);
    return [a, b, buffer.byteLength].map((n) => (n >>> 0).toString(16).padStart(8, '0')).join('');
  }

  // The smallest and the largest number, as value_range() in sample_image.py.
  function valueRange(data) {
    let low = Infinity, high = -Infinity;
    for (let i = 0; i < data.length; i += 1) {
      const v = data[i];
      if (v < low && v !== -Infinity) low = v;
      if (v > high && v !== Infinity) high = v;
    }
    return low <= high ? [low, high] : [0, 0];
  }

  // The numbers from low to high as 0 to 255 or 65535, as normalize() in sample_image.py:
  // 8 bits are worked out in single precision and rounded down, 16 bits to the nearest.
  function normalize(data, Type, [low, high]) {
    const out = new Type(data.length);
    if (!(high > low)) return out;
    const eight = Type === Uint8Array, f = Math.fround;
    const lo = f(low), span = f(f(high) - lo), factor = 65535 / (high - low);
    const nearest = (x) => {
      const down = Math.floor(x), part = x - down;
      return part > 0.5 || (part === 0.5 && down % 2) ? down + 1 : down;
    };
    for (let i = 0; i < data.length; i += 1) {
      const v = data[i] >= low ? Math.min(data[i], high) : low;      // (NaN is the lowest)
      out[i] = eight ? f(f(f(f(v) - lo) / span) * 255) : nearest((v - low) * factor);
    }
    return out;
  }

  // The picture of a file, as _load_image_from_path() in session.py makes it.
  async function picture({ shape, data }) {
    let dims = shape.slice(), values = data;
    while (dims.length > 2 && (dims[0] === 1 || dims[dims.length - 1] === 1)) dims = dims[0] === 1 ? dims.slice(1) : dims.slice(0, -1);
    const last = dims[dims.length - 1];
    if (dims.length < 2 || !data.length) throw new Error('it holds no image');
    if (dims.length > 3 || (dims.length === 3 && ![3, 4].includes(dims[0]) && ![2, 3, 4].includes(last))) {
      throw new Error('3D stacks need the viewer on a computer');
    }
    if (dims.length === 3 && [3, 4].includes(dims[0])) {      // the channels come last
      const [channels, height, width] = dims, plane = height * width;
      values = new data.constructor(data.length);
      for (let c = 0; c < channels; c += 1) for (let i = 0; i < plane; i += 1) values[i * channels + c] = data[c * plane + i];
      dims = [height, width, channels];
    }
    const [height, width, channels = 1] = dims, range = valueRange(values);
    const eight = normalize(values, Uint8Array, range), pixels = new ImageData(width, height);
    for (let i = 0; i < width * height; i += 1) {
      for (let c = 0; c < 3; c += 1) pixels.data[4 * i + c] = channels === 1 ? eight[i] : c < channels ? eight[i * channels + c] : 0;
      pixels.data[4 * i + 3] = channels === 4 ? eight[4 * i + 3] : 255;
    }
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    canvas.getContext('2d').putImageData(pixels, 0, 0);
    const blob = await new Promise((resolve) => { canvas.toBlob(resolve); });
    if (!blob) throw new Error('it is too large for this device');
    return {
      width, height, isRgb: channels > 2, url: URL.createObjectURL(blob),
      raw: channels === 1 ? normalize(values, Uint16Array, range) : null, range,
    };
  }

  function show(image) {
    if (shown) URL.revokeObjectURL(shown.url);
    shown = image;
    try {
      global.localStorage.setItem(SHOWN, image.key);
    } catch (_) {
      /* the sample image is shown the next time */
    }
    return config();
  }

  // The answer of build_config() in session.py.
  async function config() {
    const index = list.findIndex((image) => image.key === shown.key);
    const path = (image) => `${image.key}/${image.name}`;
    return {
      ...FILES.config,
      sessionId: 'local',
      width: shown.width,
      height: shown.height,
      isRgb: shown.isRgb,
      imageUrl: shown.url,
      imageDataUrl: shown.url,
      imagePath: index < 0 ? null : path(shown),
      imageName: shown.name,
      directoryEntries: list.map((image) => ({ name: image.name, path: path(image), isCurrent: image.key === shown.key })),
      directoryIndex: index < 0 ? null : index,
      directoryPath: null,
      hasPrev: index > 0,
      hasNext: index >= 0 && index < list.length - 1,
      isVolume: false,
      hasVolumeMask: false,
      hasSidecarMask: false,
      lostImage: null,
      // (if this cannot be read, the page asks for them, and then protects them. A browser that
      // refuses the database altogether has none.)
      savedState: { key: shown.key, exists: Boolean(await get('edits', shown.key).catch((err) => Boolean(global.indexedDB) && err.name !== 'SecurityError')) },
    };
  }

  // The image of _generate_fallback_image() in sample_image.py.
  async function sample() {
    const n = 256, data = new Uint8Array(n * n);
    for (let i = 0; i < data.length; i += 1) {
      const x = -1 + (2 * (i % n)) / (n - 1), y = -1 + (2 * Math.floor(i / n)) / (n - 1), r2 = x * x + y * y;
      const light = Math.sin(8 * Math.sqrt(r2)) * Math.exp(-r2) + Math.exp(-6.5 * ((x + 0.4) ** 2 + (y - 0.3) ** 2));
      data[i] = Math.min(Math.max((light + 1) / 2, 0), 1) * 255;
    }
    return { key: 'sample', name: SAMPLE, ...await picture({ shape: [n, n], data }) };
  }

  async function add(file) {
    try {
      const buffer = await file.arrayBuffer(), key = contentKey(buffer);
      const image = { key, name: file.name, ...await picture(await global.ViewerImageFile.read(buffer)) };
      const known = list.find((other) => other.key === key);
      const entry = { key, name: file.name, added: known ? known.added : Date.now(), size: buffer.byteLength };
      const others = list.filter((other) => other !== known);
      const dropped = others.slice(0, Math.max(0, others.length + 1 - KEPT_IMAGES));
      try {
        await transact(['images', 'files'], 'readwrite', (t) => {
          t.objectStore('images').put(entry);
          t.objectStore('files').put(buffer, key);
          dropped.forEach((old) => {
            t.objectStore('images').delete(old.key);
            t.objectStore('files').delete(old.key);
          });
        });
        list = others.filter((other) => !dropped.includes(other)).concat(entry).sort((a, b) => a.added - b.added);
        global.ViewerNotice.hide(NOTICE);
      } catch (err) {
        tell(`${file.name} is open, but this device could not keep a copy (${err.message}). Open the file again next time: the edits on it come back with it.`);
      }
      return await show(image);
    } catch (err) {
      tell(`${file.name} could not be opened (${err.message}).`);
      throw err;
    }
  }

  async function open(entry) {
    const buffer = await get('files', entry.key);
    if (!buffer) throw new Error('its copy is gone');
    return show({ key: entry.key, name: entry.name, ...await picture(await global.ViewerImageFile.read(buffer)) });
  }

  function tell(text) {
    global.ViewerNotice.show(NOTICE, text, { actions: [{ label: 'Dismiss', onClick: () => global.ViewerNotice.hide(NOTICE) }] });
  }

  // ------------------------------------------------------------------ the requests of the page

  const answers = {
    '/api/upload_image': async (body) => ({ ok: true, config: await add(body.get('file')) }),
    '/api/open_image': async (body) => {
      const { path, direction } = JSON.parse(body), here = list.findIndex((image) => image.key === shown.key);
      const entry = path ? list.find((image) => path.startsWith(`${image.key}/`)) : list[here + (direction === 'next' ? 1 : -1)];
      if (!entry) return { ok: false, error: 'no such image' };
      return { ok: true, config: await open(entry) };
    },
    '/api/plugins': async () => ({ plugins: [], active: null }),
    '/api/log': async () => ({}),
  };

  const fetchFromNetwork = global.fetch.bind(global);
  global.fetch = async (input, init) => {
    const url = typeof input === 'string' ? input : (input && input.url) || String(input);
    if (!url.startsWith('/api/')) return fetchFromNetwork(input, init);
    const answer = answers[url.split('?')[0]];
    const reply = (value, status) => new Response(JSON.stringify(value), { status, headers: { 'Content-Type': 'application/json' } });
    if (!answer) return reply({ error: 'this needs the viewer on a computer' }, 501);
    try {
      return reply(await answer(init && init.body), 200);
    } catch (err) {
      return reply({ error: err.message }, 500);
    }
  };
  const beacon = global.navigator.sendBeacon && global.navigator.sendBeacon.bind(global.navigator);
  if (beacon) global.navigator.sendBeacon = (url, data) => String(url).startsWith('/api/') || beacon(url, data);

  // ------------------------------------------------------------------ the workers of the page

  // In the place of state-worker.js. The arrays are copied at once, as for a worker, because
  // the next stroke changes them.
  async function edits({ method, url, state, image, labels, size }) {
    const [path, query] = url.split('?');
    if (path.startsWith('/api/save_labels/')) return labelFile(image, labels, size);
    const key = path.split('/').pop(), copy = state && structuredClone(state);
    if (method === 'GET') {
      const saved = await get('edits', key);
      if (!saved) throw Object.assign(new Error('there are none'), { status: 404 });
      return { revision: saved.revision, state: saved.state };
    }
    if (method === 'DELETE') {
      await transact('edits', 'readwrite', (t) => { t.objectStore('edits').delete(key); });
      return {};
    }
    const from = new URLSearchParams(query), base = Number(from.get('base')), page = from.get('page');
    try {
      return await transact('edits', 'readwrite', (t, answer) => {      // (as StateStore in state_store.py)
        const store = t.objectStore('edits');
        store.get(key).onsuccess = ({ target: { result: saved } }) => {
          if (saved && saved.revision !== base && saved.page !== page) {
            answer.error = Object.assign(new Error('another window has saved other edits'), { status: 409, detail: { revision: saved.revision } });
            t.abort();
            return;
          }
          const revision = Math.max(saved ? saved.revision : 0, base) + 1;
          store.put({ revision, page, state: copy }, key);
          answer.value = { revision };
        };
      });
    } catch (err) {
      if (err.status) throw err;
      const full = err.name === 'QuotaExceededError';
      throw Object.assign(new Error(full ? 'this device has no space left' : err.message), { mayPass: true });
    }
  }

  // `image` is the one on the page. `shown` can be another one, which was read since.
  function labelFile(image, labels, [width, height]) {
    const cells = new Set(labels);
    cells.delete(0);
    const name = image === SAMPLE ? 'sample' : image.replace(/\.[^.]+$/, '');
    return { cells: cells.size, name: `${name}_masks.tif`, tiff: global.ViewerImageFile.labels(labels, width, height) };
  }

  // The N-color engine: its files import each other, here under the addresses of blobs.
  function engine() {
    const blob = (parts, type) => URL.createObjectURL(new Blob(parts, { type }));
    const script = (text) => blob([text], 'text/javascript');
    const wasm = blob([Uint8Array.from(atob(FILES.wasm), (c) => c.charCodeAt(0))], 'application/wasm');
    const load = script(`import createCore from '${script(FILES.core)}';
      export const loadCore = () => createCore({ locateFile: () => '${wasm}' });`);
    const ncolor = script(FILES.ncolor.replace("'./load.mjs'", `'${load}'`));
    return script(FILES.worker.replace("'../vendor/ncolor/ncolor.mjs'", `'${ncolor}'`));
  }

  const workers = {
    '/static/js/state-worker.js': () => ({ start() {}, call: edits }),
    '/static/js/ncolor-worker.js': engine,
  };

  // ------------------------------------------------------------------ start

  async function start() {
    let config = null;
    try {
      const all = await transact('images', 'readonly', (t, answer) => {
        t.objectStore('images').getAll().onsuccess = (evt) => { answer.value = evt.target.result; };
      });
      list = all.sort((a, b) => a.added - b.added);
      const last = list.find((image) => image.key === global.localStorage.getItem(SHOWN));
      if (last) config = await open(last);
    } catch (err) {
      console.warn('the last image could not be opened', err);
    }
    global.__VIEWER_CONFIG__ = config || await show(await sample());
    // The scripts of the viewer expect to run while the page is loading, and start their work
    // at the events that follow. The page is loaded by now, so they get these events from here.
    const viewer = document.createElement('script');
    viewer.textContent = document.getElementById('viewerScripts').textContent;
    Object.defineProperty(document, 'readyState', { value: 'loading', configurable: true });
    document.body.appendChild(viewer);
    delete document.readyState;
    document.dispatchEvent(new Event('DOMContentLoaded'));
    global.dispatchEvent(new Event('load'));
    let folded = null, places = null;
    try {
      folded = JSON.parse(global.localStorage.getItem(FOLDED));
      places = JSON.parse(global.localStorage.getItem(PLACES));
    } catch (_) {
      /* all panes start as icons, in the middle of the edges */
    }
    global.ViewerUI.floatPanes({
      collapsed: folded || undefined,
      onChange: (ids) => { global.localStorage.setItem(FOLDED, JSON.stringify(ids)); },
      places: places || undefined,
      onMove: (now) => { global.localStorage.setItem(PLACES, JSON.stringify(now)); },
    });
    // Asks the browser not to clear the edits when it runs short of space.
    if (global.navigator.storage && global.navigator.storage.persist) global.navigator.storage.persist().catch(() => {});
  }

  global.ViewerLocal = {
    start,
    worker: (url) => workers[url](),
    // the full precision copy of the image at `url`, see fetchRawU16 in app.js
    raw: (url) => (shown && shown.url === url && shown.raw ? { u16: shown.raw, range: shown.range } : null),
  };
})(window);
