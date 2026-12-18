import * as THREE from "three";
import { LEAF, WINDOW, WINDOW_Y, WINDOW_Y_BELOW, columnVoxels } from "../terrain";

// The tracer marches a fixed-size box of voxels that follows the player, so the
// world can be generated forever without growing the texture or the shader
// constants. `originX`/`originZ` are the world coordinates of cell 0 and stay on
// a chunk boundary, which keeps the box stable while the player walks inside it.
export const VOXEL_GRID = { x: WINDOW, y: WINDOW_Y, z: WINDOW } as const;
const MAX_FIELD_DISTANCE = 24;

const { x: GX, y: GY, z: GZ } = VOXEL_GRID;
const CELLS = GX * GY * GZ;

const cellIndex = (x: number, y: number, z: number) => (z * GY + y) * GX + x;

export function gridOrigin(originX: number, originZ: number) {
  return new THREE.Vector3(originX - 0.5, -WINDOW_Y_BELOW - 0.5, originZ - 0.5);
}

function toByte(value: number) {
  return Math.round(THREE.MathUtils.clamp(value, 0, 1) * 255);
}

const colorScratch = new THREE.Color();

export type VoxelWindow = {
  volume: Uint8Array;
  solid: Uint8Array;
  originX: number;
  originZ: number;
};

export function buildVoxelWindow(originX: number, originZ: number): VoxelWindow {
  const volume = new Uint8Array(CELLS * 4);
  const solid = new Uint8Array(CELLS);

  for (let gz = 0; gz < GZ; gz++) {
    const wz = originZ + gz;
    for (let gx = 0; gx < GX; gx++) {
      const wx = originX + gx;
      for (const [y, packed] of columnVoxels(wx, wz)) {
        const gy = y + WINDOW_Y_BELOW;
        if (gy < 0 || gy >= GY) continue;
        const i = cellIndex(gx, gy, gz);
        colorScratch.setHex(packed);
        volume[i * 4] = toByte(colorScratch.r);
        volume[i * 4 + 1] = toByte(colorScratch.g);
        volume[i * 4 + 2] = toByte(colorScratch.b);
        // Alpha still means "solid" to the traversal (both values clear the 0.5 test),
        // but the spare step leaves the shader one way to recognise a canopy cell:
        // 254 is a leaf, 255 is everything that never moves.
        volume[i * 4 + 3] = packed === LEAF ? 254 : 255;
        solid[i] = 1;
      }
    }
  }
  return { volume, solid, originX, originZ };
}

// One texel per x/z column of the window: the grid height of the top face of the
// highest solid cell in it, counting leaves. Rain particles are stopped by this, so a
// drop lands on a canopy or on the ground instead of falling through the world into a
// cave. The value is a cell count, so it fits in a byte (the window is 32 tall) and the
// shader turns it back into a world height with the grid origin.
export function buildSurfaceMap(solid: Uint8Array): Uint8Array {
  const out = new Uint8Array(GX * GZ * 4);
  for (let gz = 0; gz < GZ; gz++) {
    for (let gx = 0; gx < GX; gx++) {
      let top = -1;
      for (let gy = GY - 1; gy >= 0; gy--) {
        if (solid[cellIndex(gx, gy, gz)]) {
          top = gy + 1;
          break;
        }
      }
      const i = (gz * GX + gx) * 4;
      out[i] = top < 0 ? 0 : top;
      out[i + 3] = 255;
    }
  }
  return out;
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
function nearestSites(mask: Uint8Array): Sites {
  const index = cellIndex;
  const cells = CELLS;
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

// Distance field of the voxel window: for every cell, the distance from its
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
export function buildVoxelDistanceField(solid: Uint8Array): Uint16Array {
  const index = cellIndex;
  const sites = nearestSites(solid);

  // Red channel: the distance to the nearest solid surface. The other channels
  // are unused, the shader only reads the clearance.
  const out = new Uint16Array(CELLS * 4);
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

// IEEE 754 float32 -> float16. The scratch pair is hoisted because a window
// rebuild converts every cell of the grid, and allocating per call showed up in
// the measured rebuild cost.
const halfF32 = new Float32Array(1);
const halfI32 = new Int32Array(halfF32.buffer);
function toHalf(value: number): number {
  halfF32[0] = value;
  const x = halfI32[0]!;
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
