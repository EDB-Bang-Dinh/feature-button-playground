import * as THREE from "three";
import type { VoxelScene } from "../terrain";

export const VOXEL_GRID = { x: 72, y: 32, z: 72 } as const;
const INDEX_OFFSET = { x: 36, y: 8, z: 36 } as const;
// Distance field values above this are clamped: beyond it nothing changes the
// shadow, and it keeps the value inside the half float range.
const MAX_FIELD_DISTANCE = 24;

// Each voxel is a unit cube centered on its integer world coordinate, so the grid's minimum corner sits half a unit below.
export const VOXEL_GRID_ORIGIN = new THREE.Vector3(
  -INDEX_OFFSET.x - 0.5,
  -INDEX_OFFSET.y - 0.5,
  -INDEX_OFFSET.z - 0.5,
);

const TRUNK_COLOR = new THREE.Color("#5b3d22");
const LEAF_COLOR = new THREE.Color("#3f8a2c");

function toByte(value: number) {
  return Math.round(THREE.MathUtils.clamp(value, 0, 1) * 255);
}

function writeVoxel(data: Uint8Array, wx: number, wy: number, wz: number, color: THREE.Color) {
  const x = wx + INDEX_OFFSET.x,
    y = wy + INDEX_OFFSET.y,
    z = wz + INDEX_OFFSET.z;
  if (x < 0 || y < 0 || z < 0 || x >= VOXEL_GRID.x || y >= VOXEL_GRID.y || z >= VOXEL_GRID.z)
    return;
  const i = ((z * VOXEL_GRID.y + y) * VOXEL_GRID.x + x) * 4;
  data[i] = toByte(color.r);
  data[i + 1] = toByte(color.g);
  data[i + 2] = toByte(color.b);
  data[i + 3] = 255;
}

export function buildVoxelVolume(scene: VoxelScene): Uint8Array {
  const data = new Uint8Array(VOXEL_GRID.x * VOXEL_GRID.y * VOXEL_GRID.z * 4);
  for (const [x, y, z, color] of scene.blocks) writeVoxel(data, x, y, z, color);
  for (const cube of scene.trunks) {
    const [x = 0, y = 0, z = 0] = cube;
    writeVoxel(data, x, y, z, TRUNK_COLOR);
  }
  for (const cube of scene.leaves) {
    const [x = 0, y = 0, z = 0] = cube;
    writeVoxel(data, x, y, z, LEAF_COLOR);
  }
  return data;
}

// Distance field of the voxel grid: the distance (in world units) from every
// empty cell to the nearest solid cell. The soft shadow marches this field, so
// the penumbra of the sun is a smooth gradient instead of the steps a few
// shadow rays would give.
export function buildVoxelDistanceField(scene: VoxelScene): Uint16Array {
  // RGBA half floats: the distance in the red channel, the rest is padding.
  const { x: GX, y: GY, z: GZ } = VOXEL_GRID;
  const cells = GX * GY * GZ;
  const dist = new Float32Array(cells);
  dist.fill(1e6);

  const index = (x: number, y: number, z: number) => (z * GY + y) * GX + x;
  const mark = (wx: number, wy: number, wz: number) => {
    const x = wx + INDEX_OFFSET.x,
      y = wy + INDEX_OFFSET.y,
      z = wz + INDEX_OFFSET.z;
    if (x < 0 || y < 0 || z < 0 || x >= GX || y >= GY || z >= GZ) return;
    dist[index(x, y, z)] = 0;
  };
  for (const [x, y, z] of scene.blocks) mark(x, y, z);
  for (const [x = 0, y = 0, z = 0] of scene.trunks) mark(x, y, z);
  for (const [x = 0, y = 0, z = 0] of scene.leaves) mark(x, y, z);

  // Two-pass chamfer transform (3D, 1 / sqrt(2) / sqrt(3) weights).
  const diag = Math.SQRT2;
  const tri = Math.sqrt(3);
  const forward = [
    [-1, 0, 0, 1],
    [0, -1, 0, 1],
    [0, 0, -1, 1],
    [-1, -1, 0, diag],
    [-1, 0, -1, diag],
    [0, -1, -1, diag],
    [-1, -1, -1, tri],
  ];
  for (let z = 0; z < GZ; z++) {
    for (let y = 0; y < GY; y++) {
      for (let x = 0; x < GX; x++) {
        const i = index(x, y, z);
        let d = dist[i]!;
        if (d === 0) continue;
        for (const [ox = 0, oy = 0, oz = 0, w = 1] of forward) {
          const nx = x + ox,
            ny = y + oy,
            nz = z + oz;
          if (nx < 0 || ny < 0 || nz < 0 || nx >= GX || ny >= GY || nz >= GZ) continue;
          const nd = dist[index(nx, ny, nz)]! + w;
          if (nd < d) d = nd;
        }
        dist[i] = d;
      }
    }
  }
  for (let z = GZ - 1; z >= 0; z--) {
    for (let y = GY - 1; y >= 0; y--) {
      for (let x = GX - 1; x >= 0; x--) {
        const i = index(x, y, z);
        let d = dist[i]!;
        if (d === 0) continue;
        for (const [ox = 0, oy = 0, oz = 0, w = 1] of forward) {
          const nx = x - ox,
            ny = y - oy,
            nz = z - oz;
          if (nx < 0 || ny < 0 || nz < 0 || nx >= GX || ny >= GY || nz >= GZ) continue;
          const nd = dist[index(nx, ny, nz)]! + w;
          if (nd < d) d = nd;
        }
        dist[i] = d;
      }
    }
  }

  // Distance to the surface of the solid cell (its centre is half a unit away),
  // stored as half floats so the texture can be filtered linearly. The value is
  // capped so it never overflows the half float range. The distance goes into
  // the red channel of an RGBA texture, the rest is padding.
  const out = new Uint16Array(cells * 4);
  for (let i = 0; i < cells; i++) {
    const d = Math.min(Math.max(0, dist[i]! - 0.5), MAX_FIELD_DISTANCE);
    out[i * 4] = toHalf(d);
    out[i * 4 + 1] = 0;
    out[i * 4 + 2] = 0;
    out[i * 4 + 3] = toHalf(1);
  }
  return out;
}

// IEEE 754 float32 -> float16.
function toHalf(value: number): number {
  const f32 = new Float32Array(1);
  const i32 = new Int32Array(f32.buffer);
  f32[0] = value;
  const x = i32[0]!;
  const sign = (x >> 16) & 0x8000;
  let mantissa = (x >> 12) & 0x07ff;
  const exponent = (x >> 23) & 0xff;
  if (exponent < 103) return sign;
  if (exponent > 142) return sign | 0x7c00;
  if (exponent < 113) {
    mantissa |= 0x0800;
    return sign | ((mantissa >> (114 - exponent)) + ((mantissa >> (113 - exponent)) & 1));
  }
  let bits = sign | ((exponent - 112) << 10) | (mantissa >> 1);
  bits += mantissa & 1;
  return bits;
}
