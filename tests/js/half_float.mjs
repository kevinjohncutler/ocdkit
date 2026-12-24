/* Half-precision floats by their definition, as a reference for the tests. Node 22
 * has no Float16Array, and neither has every browser that can show the 3D view.
 */

/** The number that the 16 bits `h` stand for. */
export function decodeHalf(h) {
  const sign = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
  if (e === 31) return m ? NaN : sign * Infinity;
  return sign * (e ? 1024 + m : m) * 2 ** (Math.max(e, 1) - 25);
}

const FINITE = Float64Array.from({ length: 0x7c00 }, (_, h) => decodeHalf(h));   // ascending

/** The bits of the half nearest to `x`; of two equally near ones, the even one. */
export function encodeHalf(x) {
  if (Number.isNaN(x)) return 0x7e00;
  const sign = x < 0 || Object.is(x, -0) ? 0x8000 : 0, a = Math.abs(x);
  let lo = 0, hi = 0x7c00;                       // neighbors: FINITE[lo] <= a < FINITE[hi]
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (FINITE[mid] <= a) lo = mid; else hi = mid; }
  const above = hi < 0x7c00 ? FINITE[hi] : 65536, d = (a - FINITE[lo]) - (above - a);
  return sign | (d < 0 || (d === 0 && lo % 2 === 0) ? lo : hi);
}
