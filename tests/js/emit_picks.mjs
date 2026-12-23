/* Emit brush picks of the real 3D view, so a Python test can compare them with the server's
 * picks along the same rays. Usage: node emit_picks.mjs [z step] -> JSON on stdout. */
import { VolumeGPU, makeCanvas, volume } from "./fake_webgpu.mjs";

const shape = [10, 20, 24];
const label = (x, y, z) => {
  const s = Math.sin(x * 12.9 + y * 78.2 + z * 37.7) * 43758.5, f = s - Math.floor(s);
  return f < 0.1 ? 1 + Math.floor(f * 2000) : 0;
};
const view = await VolumeGPU.create(makeCanvas(), volume(shape, label));
view.setZScale(parseFloat(process.argv[2] ?? "1"));
view.setWindow(254, 255);                                      // (only the labels show)
const picks = [];
// (not the middle of the canvas, where the ray meets the edge between voxels)
for (let py = 63; py < 340; py += 14) for (let px = 63; px < 340; px += 14) {
  const hit = view.pickBrush(px, py);
  picks.push({ ...view.pickRayWorld(px, py), voxel: hit && hit.voxel });
}
process.stdout.write(JSON.stringify({ shape, mask: Array.from(view._labHost), picks }));
view.destroy();                                                // (it would keep Node running)
