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

// Squared distance to the nearest site of the given mask, keeping the index of
// that site so the direction to the closest surface can be recovered.
const EMPTY_CELL = 1e6;

type Sites = {
  sq: Float32Array;
  x: Int32Array;
  y: Int32Array;
  z: Int32Array;
};

function edt1d(
  f: Float32Array,
  n: number,
  d: Float32Array,
  site: Int32Array,
  v: Int32Array,
  z: Float32Array,
) {
  let k = 0;
  v[0] = 0;
  z[0] = -Infinity;
  z[1] = Infinity;
  for (let q = 1; q < n; q++) {
    let s = (f[q]! + q * q - (f[v[k]!]! + v[k]! * v[k]!)) / (2 * q - 2 * v[k]!);
    while (s <= z[k]!) {
      k--;
      s = (f[q]! + q * q - (f[v[k]!]! + v[k]! * v[k]!)) / (2 * q - 2 * v[k]!);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = Infinity;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1]! < q) k++;
    const p = v[k]!;
    d[q] = (q - p) * (q - p) + f[p]!;
    site[q] = p;
  }
}

// Exact Euclidean distance transform (Felzenszwalb & Huttenlocher) over the
// sites of the mask: three separable 1D passes over squared distances.
function nearestSites(mask: Uint8Array, GX: number, GY: number, GZ: number): Sites {
  const cells = GX * GY * GZ;
  const index = (x: number, y: number, z: number) => (z * GY + y) * GX + x;
  const sq = new Float32Array(cells).fill(EMPTY_CELL);
  const siteX = new Int32Array(cells).fill(-1);
  const siteY = new Int32Array(cells).fill(-1);
  const siteZ = new Int32Array(cells).fill(-1);

  const maxLen = Math.max(GX, GY, GZ);
  const line = new Float32Array(maxLen);
  const lineOut = new Float32Array(maxLen);
  const lineSite = new Int32Array(maxLen);
  const carryX = new Int32Array(maxLen);
  const carryY = new Int32Array(maxLen);
  const v = new Int32Array(maxLen);
  const zArr = new Float32Array(maxLen + 1);

  for (let i = 0; i < cells; i++) if (mask[i]) sq[i] = 0;

  // Pass along x.
  for (let z = 0; z < GZ; z++) {
    for (let y = 0; y < GY; y++) {
      const base = index(0, y, z);
      for (let x = 0; x < GX; x++) line[x] = sq[base + x]!;
      edt1d(line, GX, lineOut, lineSite, v, zArr);
      for (let x = 0; x < GX; x++) {
        sq[base + x] = lineOut[x]!;
        siteX[base + x] = lineSite[x]!;
      }
    }
  }
  // Pass along y, carrying the x coordinate of the site.
  for (let z = 0; z < GZ; z++) {
    for (let x = 0; x < GX; x++) {
      for (let y = 0; y < GY; y++) {
        const i = index(x, y, z);
        line[y] = sq[i]!;
        carryX[y] = siteX[i]!;
      }
      edt1d(line, GY, lineOut, lineSite, v, zArr);
      for (let y = 0; y < GY; y++) {
        const i = index(x, y, z);
        sq[i] = lineOut[y]!;
        siteY[i] = lineSite[y]!;
        siteX[i] = carryX[lineSite[y]!]!;
      }
    }
  }
  // Pass along z, carrying the x and y coordinates of the site.
  for (let y = 0; y < GY; y++) {
    for (let x = 0; x < GX; x++) {
      for (let z = 0; z < GZ; z++) {
        const i = index(x, y, z);
        line[z] = sq[i]!;
        carryX[z] = siteX[i]!;
        carryY[z] = siteY[i]!;
      }
      edt1d(line, GZ, lineOut, lineSite, v, zArr);
      for (let z = 0; z < GZ; z++) {
        const i = index(x, y, z);
        sq[i] = lineOut[z]!;
        siteZ[i] = lineSite[z]!;
        siteX[i] = carryX[lineSite[z]!]!;
        siteY[i] = carryY[lineSite[z]!]!;
      }
    }
  }
  return { sq, x: siteX, y: siteY, z: siteZ };
}

// Distance field of the voxel grid: for every cell, the distance from its
// centre to the nearest solid surface. The shadow march needs the clearance
// to the geometry, not to a cell centre: how far the light ray passes from
// the surface is what decides how much of the sun disc the geometry covers,
// and therefore how wide the penumbra is.
//
// The search for the closest surface starts from the cell whose centre is the
// nearest solid one (found with the exact distance transform below) and looks
// in a small window around it: a cell that is only diagonally next to it can
// have the closer surface. A chamfer approximation would quantise the field
// and show up as facets in the penumbra.
export function buildVoxelDistanceField(scene: VoxelScene): Uint16Array {
  const { x: GX, y: GY, z: GZ } = VOXEL_GRID;
  const cells = GX * GY * GZ;
  const index = (x: number, y: number, z: number) => (z * GY + y) * GX + x;

  const solid = new Uint8Array(cells);
  const mark = (wx: number, wy: number, wz: number) => {
    const x = wx + INDEX_OFFSET.x,
      y = wy + INDEX_OFFSET.y,
      z = wz + INDEX_OFFSET.z;
    if (x < 0 || y < 0 || z < 0 || x >= GX || y >= GY || z >= GZ) return;
    solid[index(x, y, z)] = 1;
  };
  for (const [x, y, z] of scene.blocks) mark(x, y, z);
  for (const [x = 0, y = 0, z = 0] of scene.trunks) mark(x, y, z);
  for (const [x = 0, y = 0, z = 0] of scene.leaves) mark(x, y, z);

  const sites = nearestSites(solid, GX, GY, GZ);

  // Red channel: the distance to the nearest solid surface. The other channels
  // are unused, the shader only reads the clearance.
  const out = new Uint16Array(cells * 4);
  for (let cz = 0; cz < GZ; cz++) {
    for (let cy = 0; cy < GY; cy++) {
      for (let cx = 0; cx < GX; cx++) {
        const i = index(cx, cy, cz);
        if (solid[i]) {
          out[i * 4] = 0;
          continue;
        }
        const sx = sites.x[i]!,
          sy = sites.y[i]!,
          sz = sites.z[i]!;
        if (sx < 0) {
          out[i * 4] = toHalf(MAX_FIELD_DISTANCE);
          continue;
        }
        const px = cx + 0.5,
          py = cy + 0.5,
          pz = cz + 0.5;
        let best = MAX_FIELD_DISTANCE;
        for (let dz = -2; dz <= 2; dz++) {
          for (let dy = -2; dy <= 2; dy++) {
            for (let dx = -2; dx <= 2; dx++) {
              const nx = sx + dx,
                ny = sy + dy,
                nz = sz + dz;
              if (nx < 0 || ny < 0 || nz < 0 || nx >= GX || ny >= GY || nz >= GZ) continue;
              if (!solid[index(nx, ny, nz)]) continue;
              const ex = Math.max(Math.abs(px - (nx + 0.5)) - 0.5, 0);
              const ey = Math.max(Math.abs(py - (ny + 0.5)) - 0.5, 0);
              const ez = Math.max(Math.abs(pz - (nz + 0.5)) - 0.5, 0);
              const d = Math.sqrt(ex * ex + ey * ey + ez * ez);
              if (d < best) best = d;
            }
          }
        }
        out[i * 4] = toHalf(Math.min(best, MAX_FIELD_DISTANCE));
      }
    }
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
