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

// Signed distance field of the voxel grid: distance (in world units) from each
// cell to the nearest solid surface, negative inside solid cells (their centre
// is half a unit in). The sign makes the interpolation cross zero exactly at
// the voxel faces, so the shadow march reads the true sub-voxel distance near a
// surface instead of a 0.5 floor; without it the sun's penumbra collapses into
// hard, grid-aligned edges and light leaks along every silhouette.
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

  // Exact Euclidean distance transform (Felzenszwalb & Huttenlocher): three
  // separable passes over the squared distances. The chamfer approximation
  // this replaces has diagonal facets in its level sets, which showed up as
  // wedge-shaped steps inside every penumbra.
  const line = new Float32Array(Math.max(GX, GY, GZ));
  const lineOut = new Float32Array(Math.max(GX, GY, GZ));
  const sites = new Int32Array(Math.max(GX, GY, GZ));
  const edges = new Float32Array(Math.max(GX, GY, GZ) + 1);
  const edt1d = (len: number) => {
    let k = 0;
    sites[0] = 0;
    edges[0] = -Infinity;
    edges[1] = Infinity;
    for (let q = 1; q < len; q++) {
      let s = (line[q]! + q * q - (line[sites[k]!]! + sites[k]! * sites[k]!)) / (2 * q - 2 * sites[k]!);
      while (s <= edges[k]!) {
        k--;
        s = (line[q]! + q * q - (line[sites[k]!]! + sites[k]! * sites[k]!)) / (2 * q - 2 * sites[k]!);
      }
      k++;
      sites[k] = q;
      edges[k] = s;
      edges[k + 1] = Infinity;
    }
    k = 0;
    for (let q = 0; q < len; q++) {
      while (edges[k + 1]! < q) k++;
      lineOut[q] = (q - sites[k]!) * (q - sites[k]!) + line[sites[k]!]!;
    }
  };
  for (let z = 0; z < GZ; z++) {
    for (let y = 0; y < GY; y++) {
      const base = index(0, y, z);
      for (let x = 0; x < GX; x++) line[x] = dist[base + x]!;
      edt1d(GX);
      for (let x = 0; x < GX; x++) dist[base + x] = lineOut[x]!;
    }
  }
  for (let z = 0; z < GZ; z++) {
    for (let x = 0; x < GX; x++) {
      for (let y = 0; y < GY; y++) line[y] = dist[index(x, y, z)]!;
      edt1d(GY);
      for (let y = 0; y < GY; y++) dist[index(x, y, z)] = lineOut[y]!;
    }
  }
  for (let y = 0; y < GY; y++) {
    for (let x = 0; x < GX; x++) {
      for (let z = 0; z < GZ; z++) line[z] = dist[index(x, y, z)]!;
      edt1d(GZ);
      for (let z = 0; z < GZ; z++) dist[index(x, y, z)] = lineOut[z]!;
    }
  }

  // Distance to the surface of the solid cell (its centre is half a unit in),
  // kept signed so the linear texture filter interpolates the true distance at
  // the faces. Capped so it never overflows the half float range. The distance
  // goes into the red channel of an RGBA texture, the rest is padding.
  const out = new Uint16Array(cells * 4);
  for (let i = 0; i < cells; i++) {
    const d = Math.min(Math.sqrt(dist[i]!) - 0.5, MAX_FIELD_DISTANCE);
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
