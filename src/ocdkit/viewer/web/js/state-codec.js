/* ViewerStateCodec: the saved state of an image as bytes, and back.
 *
 *   "ocdview1" | length of the header (uint32) | header | arrays
 *
 * The header is the state as JSON, with { $array, offset, length } in the place of every
 * typed array: its type, where it starts after the header, and its number of elements. The
 * arrays are stored as they are. As base64 in the JSON they would be a third larger, and
 * the save of a large image would be longer than the longest string of a browser.
 */
(function initViewerStateCodec(global) {
  'use strict';

  const MAGIC = 'ocdview1';
  const PREFIX = MAGIC.length + 4;
  const TYPES = { Uint8Array, Uint32Array, Float32Array };

  // The pieces of the save, for a Blob. The arrays among them are not copied.
  function pack(state) {
    const arrays = [];
    let offset = 0;
    const header = new TextEncoder().encode(JSON.stringify(state, (_, value) => {
      if (!ArrayBuffer.isView(value)) return value;
      const place = { $array: value.constructor.name, offset, length: value.length };
      if (!TYPES[place.$array]) throw new Error(`cannot save a ${place.$array}`);
      arrays.push(value);
      offset += value.byteLength;
      return place;
    }));
    const length = new DataView(new ArrayBuffer(4));
    length.setUint32(0, header.length, true);
    return [MAGIC, length, header, ...arrays];
  }

  // Every array gets a buffer of its own, so that none keeps the others in memory.
  function unpack(buffer) {
    const text = (start, length) => new TextDecoder().decode(new Uint8Array(buffer, start, length));
    if (buffer.byteLength < PREFIX || text(0, MAGIC.length) !== MAGIC) throw new Error('the format is unknown');
    const headerLength = new DataView(buffer).getUint32(MAGIC.length, true);
    const start = PREFIX + headerLength;
    return JSON.parse(text(PREFIX, headerLength), (_, value) => {
      if (!value || !value.$array) return value;
      const type = TYPES[value.$array];
      const from = start + value.offset;
      return new type(buffer.slice(from, from + value.length * type.BYTES_PER_ELEMENT), 0, value.length);
    });
  }

  global.ViewerStateCodec = { pack, unpack };
})(typeof window !== 'undefined' ? window : globalThis);
