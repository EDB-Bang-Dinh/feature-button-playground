import * as THREE from "three";
import type { VoxelScene } from "../terrain";

export const VOXEL_GRID = { x: 72, y: 32, z: 72 } as const;
const INDEX_OFFSET = { x: 36, y: 8, z: 36 } as const;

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
