/* image-file.js: reads and writes image files in the page, for a viewer without a server.
 *
 * ViewerImageFile.read(buffer, name) resolves to { shape, data }: the numbers of a TIFF or
 * NumPy file as the server's readers return them, in the order of `shape` ([y, x], [y, x, c],
 * or with more axes in front). Anything else is left to the browser, as [y, x, 3].
 * ViewerImageFile.labels(values, width, height) is the bytes of a TIFF of cell labels.
 */
(function initViewerImageFile(global) {
  'use strict';

  const TYPES = {
    u1: Uint8Array, u2: Uint16Array, u4: Uint32Array, i1: Int8Array, i2: Int16Array, i4: Int32Array,
    f4: Float32Array, f8: Float64Array, u8: global.BigUint64Array, i8: global.BigInt64Array, f2: global.Float16Array,
  };

  async function inflate(bytes) {
    const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'));
    return new Uint8Array(await new Response(stream).arrayBuffer());
  }

  function unpackBits(bytes, size) {
    const out = new Uint8Array(size);
    for (let i = 0, o = 0; i < bytes.length && o < size;) {
      const n = (bytes[i++] << 24) >> 24;
      if (n >= 0) {
        out.set(bytes.subarray(i, i + Math.min(n + 1, size - o)), o);
        i += n + 1;
        o += n + 1;
      } else if (n !== -128) {
        out.fill(bytes[i++], o, o + 1 - n);
        o += 1 - n;
      }
    }
    return out;
  }

  // The LZW of TIFF: codes from the highest bit on, which get longer one code early.
  function unLzw(bytes, size) {
    const out = new Uint8Array(size), from = new Int32Array(4097), length = new Int32Array(4097);
    let o = 0, bits = 9, next = 258, last = -1, lastAt = 0, held = 0, have = 0;
    for (let i = 0; o < size;) {
      while (have < bits) {
        if (i >= bytes.length) return out;
        held = ((held << 8) | bytes[i++]) & 0xffffff;
        have += 8;
      }
      const code = (held >> (have - bits)) & ((1 << bits) - 1);
      have -= bits;
      if (code === 257) break;
      if (code === 256) {
        bits = 9;
        next = 258;
        last = -1;
        continue;
      }
      const at = o;
      if (code < 256) out[o++] = code;
      else {
        if (code > next || (code === next && last < 0)) throw new Error('its compressed data is damaged');
        const start = code === next ? lastAt : from[code];
        const count = code === next ? length[last] + 1 || 2 : length[code];
        for (let k = 0; k < count && o < size; k += 1) out[o++] = out[start + k];
      }
      if (last >= 0 && next < 4096) {      // the last entry and the first byte of this one: they stand there already
        from[next] = lastAt;
        length[next] = (last < 256 ? 1 : length[last]) + 1;
        next += 1;
      }
      if (next + 1 >= 1 << bits && bits < 12) bits += 1;
      last = code;
      lastAt = at;
      if (code < 256) length[code] = 1;
    }
    return out;
  }

  // Bytes in the order of this device.
  function native(bytes, size, little) {
    if (little || size === 1) return bytes;
    for (let i = 0; i + size <= bytes.length; i += size) bytes.subarray(i, i + size).reverse();
    return bytes;
  }

  function typed(code, bytes) {
    const Type = TYPES[code];
    if (!Type) throw new Error('its type of numbers is not known here');
    const whole = bytes.byteLength - (bytes.byteLength % Type.BYTES_PER_ELEMENT);
    const values = new Type(bytes.slice(0, whole).buffer);
    return code === 'u8' || code === 'i8' ? Float64Array.from(values, Number) : values;
  }

  // ------------------------------------------------------------------ TIFF

  function directories(view) {
    const order = view.getUint16(0);
    const little = order === 0x4949, version = view.getUint16(2, little), big = version === 43;
    if ((!little && order !== 0x4d4d) || (version !== 42 && !big)) throw new Error('it is not a TIFF');
    const long = (at) => Number(view.getBigUint64(at, little));
    const sizes = [0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8, 4, 0, 0, 8, 8, 8];
    const readers = {
      1: (at) => view.getUint8(at), 2: (at) => view.getUint8(at), 3: (at) => view.getUint16(at, little),
      4: (at) => view.getUint32(at, little), 13: (at) => view.getUint32(at, little), 16: long, 18: long,
    };
    const all = [];
    let at = big ? long(8) : view.getUint32(4, little);
    while (at && all.length < 100000) {
      const count = big ? long(at) : view.getUint16(at, little), tags = {};
      const step = big ? 20 : 12, first = at + (big ? 8 : 2);
      for (let k = 0; k < count; k += 1) {
        const entry = first + k * step, type = view.getUint16(entry + 2, little);
        const n = big ? long(entry + 4) : view.getUint32(entry + 4, little), read = readers[type];
        if (!read) continue;
        const size = sizes[type] * n, slot = entry + (big ? 12 : 8);
        const start = size <= (big ? 8 : 4) ? slot : big ? long(slot) : view.getUint32(slot, little);
        tags[view.getUint16(entry, little)] = Array.from({ length: n }, (_, i) => read(start + i * sizes[type]));
      }
      all.push(tags);
      const end = first + count * step;
      at = big ? long(end) : view.getUint32(end, little);
    }
    return { all, little };
  }

  function layout(tags) {
    const one = (tag, otherwise) => (tags[tag] ? tags[tag][0] : otherwise);
    const width = one(256), height = one(257), samples = one(277, 1), bits = one(258, 1);
    const code = `${{ 1: 'u', 2: 'i', 3: 'f' }[one(339, 1)] || '?'}${bits / 8}`;
    if (bits !== 1 && !TYPES[code]) throw new Error(`numbers of ${bits} bits are not known here`);
    return {
      width, height, samples, bits, code, planar: one(284, 1) === 2 && samples > 1,
      compression: one(259, 1), predictor: one(317, 1), tiled: Boolean(tags[322]),
      blockWidth: one(322, width), blockHeight: tags[322] ? one(323) : Math.min(one(278, height), height),
      offsets: tags[324] || tags[273], counts: tags[325] || tags[279],
      text: tags[270] ? String.fromCharCode(...tags[270].slice(0, 4000)) : '', photometric: one(262, 1),
    };
  }

  function undoPredictor(bytes, page, little, rowSamples) {
    const { bits, code, predictor } = page, size = bits / 8;
    const perPixel = page.planar ? 1 : page.samples;
    if (predictor === 3) {      // the bytes of the numbers of a row, highest first, each kind together
      const row = rowSamples * size, line = new Uint8Array(row);
      for (let start = 0; start + row <= bytes.length; start += row) {
        const part = bytes.subarray(start, start + row);
        for (let i = perPixel; i < row; i += 1) part[i] = (part[i] + part[i - perPixel]) & 255;
        line.set(part);
        for (let i = 0; i < rowSamples; i += 1) {
          for (let b = 0; b < size; b += 1) part[i * size + size - 1 - b] = line[b * rowSamples + i];
        }
      }
      return typed(code, bytes);
    }
    const values = typed(code, native(bytes, size, little));
    if (predictor === 2) {
      for (let start = 0; start + rowSamples <= values.length; start += rowSamples) {
        for (let i = start + perPixel; i < start + rowSamples; i += 1) values[i] += values[i - perPixel];
      }
    }
    return values;
  }

  async function readPage(buffer, page, little, out, base) {
    const { width, height, samples, bits, planar, blockWidth, blockHeight } = page;
    const perPixel = planar ? 1 : samples, across = Math.ceil(width / blockWidth), down = Math.ceil(height / blockHeight);
    const lineBytes = Math.ceil((blockWidth * perPixel * bits) / 8);
    for (let k = 0; k < page.offsets.length; k += 1) {
      const plane = planar ? Math.floor(k / (across * down)) : 0, inPlane = k % (across * down);
      const top = Math.floor(inPlane / across) * blockHeight, left = (inPlane % across) * blockWidth;
      const rows = page.tiled ? blockHeight : Math.min(blockHeight, height - top);
      if (rows <= 0 || plane >= samples || !page.counts[k]) continue;      // (a tile without bytes is 0)
      let bytes = new Uint8Array(buffer, page.offsets[k], page.counts[k]);
      if (page.compression === 1) bytes = bytes.slice(0, rows * lineBytes);
      else if (page.compression === 5) bytes = unLzw(bytes, rows * lineBytes);
      else if (page.compression === 8 || page.compression === 32946) bytes = await inflate(bytes);
      else if (page.compression === 32773) bytes = unpackBits(bytes, rows * lineBytes);
      else throw new Error(`its compression (${page.compression}) is not known here`);
      const wide = Math.min(blockWidth, width - left), high = Math.min(rows, height - top);
      if (bits === 1) {
        for (let y = 0; y < high; y += 1) {
          for (let x = 0; x < wide; x += 1) out[base + (top + y) * width + left + x] = (bytes[y * lineBytes + (x >> 3)] >> (7 - (x & 7))) & 1;
        }
        continue;
      }
      const values = undoPredictor(bytes, page, little, blockWidth * perPixel);
      for (let y = 0; y < high; y += 1) {
        const from = y * blockWidth * perPixel, to = base + ((top + y) * width + left) * samples + plane;
        if (!planar) out.set(values.subarray(from, from + wide * samples), to);
        else for (let x = 0; x < wide; x += 1) out[to + x * samples] = values[from + x];
      }
    }
  }

  async function readTiff(buffer) {
    const { all, little } = directories(new DataView(buffer));
    const first = layout(all[0]);
    if (first.photometric === 3) throw new Error('its colors are in a table, which is not known here');
    // (smaller copies and thumbnails among the pages are left out)
    const same = (p) => ['width', 'height', 'samples', 'code'].every((key) => p[key] === first[key]);
    const pages = all.map(layout).filter(same);
    const size = first.width * first.height * first.samples;
    // ImageJ writes a stack of more than 4 GB, and some others, as one page and all numbers in a row
    const told = /^ImageJ=[\s\S]*?images=(\d+)/.exec(first.text), count = told && pages.length === 1 ? Number(told[1]) : pages.length;
    const Type = first.bits === 1 ? Uint8Array : /[ui]8/.test(first.code) ? Float64Array : TYPES[first.code], data = new Type(size * count);
    if (count > pages.length) {
      const bytes = new Uint8Array(buffer, first.offsets[0], size * count * Type.BYTES_PER_ELEMENT).slice();
      data.set(typed(first.code, native(bytes, Type.BYTES_PER_ELEMENT, little)));
    } else {
      for (let k = 0; k < pages.length; k += 1) await readPage(buffer, pages[k], little, data, k * size);
    }
    const shape = [first.height, first.width];
    if (first.samples > 1) shape.push(first.samples);
    if (count > 1) shape.unshift(count);
    return { shape, data };
  }

  // ------------------------------------------------------------------ NumPy, and what the browser reads

  function readNpy(buffer) {
    const view = new DataView(buffer), wide = view.getUint8(6) > 1;
    const length = wide ? view.getUint32(8, true) : view.getUint16(8, true), start = (wide ? 12 : 10) + length;
    const header = String.fromCharCode(...new Uint8Array(buffer, wide ? 12 : 10, length));
    const [, order, kind] = /'descr':\s*'([<>|=]?)(\w\d+)'/.exec(header) || [];
    const shape = (/'shape':\s*\(([^)]*)\)/.exec(header) || [, ''])[1].split(',').filter((s) => s.trim()).map(Number);
    if (!kind || /'fortran_order':\s*True/.test(header)) throw new Error('this kind of NumPy file is not known here');
    const code = kind === 'b1' ? 'u1' : kind, size = Number(code.slice(1));
    return { shape, data: typed(code, native(new Uint8Array(buffer, start).slice(), size, order !== '>')) };
  }

  // A PNG with 16 bits, or null for any other, which the browser can read as it is.
  async function readPng16(buffer) {
    const view = new DataView(buffer), width = view.getUint32(16), height = view.getUint32(20);
    const channels = { 0: 1, 2: 3, 4: 2, 6: 4 }[view.getUint8(25)];
    if (view.getUint8(24) !== 16 || view.getUint8(28)) return null;
    const packed = [];
    for (let at = 8; at + 12 <= buffer.byteLength; at += 12 + view.getUint32(at)) {
      if (view.getUint32(at + 4) === 0x49444154) packed.push(new Uint8Array(buffer, at + 8, view.getUint32(at)));      // IDAT
    }
    const bytes = await inflate(new Blob(packed)), step = 2 * channels, row = width * step;
    const out = new Uint8Array(row * height);
    for (let y = 0; y < height; y += 1) {
      const filter = bytes[y * (row + 1)], from = y * (row + 1) + 1, to = y * row;
      for (let i = 0; i < row; i += 1) {
        const a = i >= step ? out[to + i - step] : 0, b = y ? out[to + i - row] : 0, c = y && i >= step ? out[to + i - row - step] : 0;
        const pa = Math.abs(b - c), pb = Math.abs(a - c), pc = Math.abs(a + b - 2 * c);
        out[to + i] = bytes[from + i] + [0, a, b, (a + b) >> 1, pa <= pb && pa <= pc ? a : pb <= pc ? b : c][filter];
      }
    }
    return { shape: channels > 1 ? [height, width, channels] : [height, width], data: typed('u2', native(out, 2, false)) };
  }

  async function readByBrowser(buffer) {
    const url = URL.createObjectURL(new Blob([buffer]));
    try {
      const img = new Image();
      await new Promise((resolve, reject) => {
        img.onload = resolve;
        img.onerror = () => reject(new Error('this kind of file is not known here'));
        img.src = url;
      });
      const canvas = document.createElement('canvas');
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      const context = canvas.getContext('2d', { willReadFrequently: true });
      context.drawImage(img, 0, 0);
      const { data } = context.getImageData(0, 0, canvas.width, canvas.height);
      const count = canvas.width * canvas.height, rgb = new Uint8Array(3 * count);
      let gray = true;
      for (let i = 0; i < count; i += 1) {
        const [r, g, b] = [data[4 * i], data[4 * i + 1], data[4 * i + 2]];
        rgb[3 * i] = r;
        rgb[3 * i + 1] = g;
        rgb[3 * i + 2] = b;
        gray = gray && r === g && g === b;
      }
      if (!gray) return { shape: [canvas.height, canvas.width, 3], data: rgb };
      return { shape: [canvas.height, canvas.width], data: rgb.filter((_, i) => i % 3 === 0) };
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  async function read(buffer) {
    const head = new Uint8Array(buffer, 0, Math.min(6, buffer.byteLength)), text = String.fromCharCode(...head);
    if (/^(II[*+]|MM\0[*+])/.test(text)) return readTiff(buffer);
    if (text === '\x93NUMPY') return readNpy(buffer);
    if (text.startsWith('\x89PNG')) {
      const deep = await readPng16(buffer);
      if (deep) return deep;
    }
    return readByBrowser(buffer);
  }

  // ------------------------------------------------------------------ labels

  // One uncompressed strip, in the smallest type that holds the highest label.
  function labels(values, width, height) {
    let highest = 0;
    for (let i = 0; i < values.length; i += 1) if (values[i] > highest) highest = values[i];
    const Type = highest < 256 ? Uint8Array : highest < 65536 ? Uint16Array : Uint32Array, size = Type.BYTES_PER_ELEMENT;
    const tags = [[256, 4, width], [257, 4, height], [258, 3, 8 * size], [259, 3, 1], [262, 3, 1], [273, 4, 0],
      [277, 3, 1], [278, 4, height], [279, 4, width * height * size], [339, 3, 1]];
    const start = 8 + 2 + 12 * tags.length + 4 + 2, view = new DataView(new ArrayBuffer(start));
    view.setUint16(0, 0x4949);
    view.setUint16(2, 42, true);
    view.setUint32(4, 8, true);
    view.setUint16(8, tags.length, true);
    tags.forEach(([tag, type, value], k) => {
      const at = 10 + 12 * k;
      view.setUint16(at, tag, true);
      view.setUint16(at + 2, type, true);
      view.setUint32(at + 4, 1, true);
      if (type === 3) view.setUint16(at + 8, value, true);
      else view.setUint32(at + 8, tag === 273 ? start : value, true);
    });
    const out = new Uint8Array(start + values.length * size);
    out.set(new Uint8Array(view.buffer));
    out.set(new Uint8Array(Type.from(values).buffer), start);
    return out;
  }

  global.ViewerImageFile = { read, labels };
})(typeof window !== 'undefined' ? window : globalThis);
