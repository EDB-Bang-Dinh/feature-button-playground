import * as THREE from "three";

export const SIZE = 72;
export const WATER = 4.5;
export const TORCHES: [number, number][] = [
  [-4, 3],
  [6, -5],
  [-10, -8],
  [12, 9],
  [2, 14],
];

export const height = (x: number, z: number) =>
  Math.floor(
    6 +
      4 * Math.sin(x * 0.15) * Math.cos(z * 0.12) +
      3 * Math.sin(x * 0.05 + z * 0.07) +
      2 * Math.cos(z * 0.2 + x * 0.03),
  );

export const hash = (x: number, z: number) => {
  const s = Math.sin(x * 127.1 + z * 311.7) * 43758.5453;
  return s - Math.floor(s);
};

export type VoxelBlock = [x: number, y: number, z: number, color: THREE.Color];

export type VoxelScene = {
  blocks: VoxelBlock[];
  trunks: number[][];
  leaves: number[][];
  grass: number[][];
};

export function sunDirection(time: number) {
  const angle = ((time - 6) / 24) * Math.PI * 2;
  return new THREE.Vector3(Math.cos(angle), Math.sin(angle), -0.35).normalize();
}

export function skyColor(elevation: number, weather: string) {
  const night = new THREE.Color(0.02, 0.03, 0.07),
    dusk = new THREE.Color(0.95, 0.5, 0.3),
    day = new THREE.Color(0.55, 0.72, 0.95);
  const c = dusk.clone().lerp(day, THREE.MathUtils.smoothstep(elevation, 0, 0.4));
  const out = night.clone().lerp(c, THREE.MathUtils.smoothstep(elevation, -0.15, 0.05));
  if (weather !== "clear")
    out.lerp(
      new THREE.Color(0.45, 0.48, 0.52).multiplyScalar(Math.max(elevation, 0.1) + 0.2),
      weather === "storm" ? 0.8 : 0.55,
    );
  return out;
}

let cachedVoxelScene: VoxelScene | null = null;

export function getVoxelScene(): VoxelScene {
  cachedVoxelScene ??= buildVoxelScene();
  return cachedVoxelScene;
}

function buildVoxelScene(): VoxelScene {
  const blocks: VoxelBlock[] = [],
    trunks: number[][] = [],
    leaves: number[][] = [],
    grass: number[][] = [];
  for (let x = 0; x < SIZE; x++)
    for (let z = 0; z < SIZE; z++) {
      const wx = x - SIZE / 2,
        wz = z - SIZE / 2,
        h = height(wx, wz);
      const low =
        Math.min(
          h,
          height(wx + 1, wz),
          height(wx - 1, wz),
          height(wx, wz + 1),
          height(wx, wz - 1),
        ) - 1;
      for (let y = Math.max(low, h - 4); y <= h; y++) {
        let c: string;
        if (y === h)
          c = h <= WATER + 0.5 ? "#d8c58a" : h > 12 ? "#f2f4f7" : h > 10 ? "#8a8a8a" : "#5fa83b";
        else c = y > h - 2 && h > WATER + 0.5 && h <= 10 ? "#7a5534" : "#7c7c7c";
        blocks.push([wx, y, wz, new THREE.Color(c)]);
      }
      const r = hash(wx, wz);
      if (h > WATER + 1 && h < 10) {
        if (r < 0.025 && Math.abs(wx) < 33 && Math.abs(wz) < 33) {
          for (let t = 1; t <= 4; t++) trunks.push([wx, h + t, wz]);
          for (let a = -1; a <= 1; a++)
            for (let b = -1; b <= 1; b++)
              for (let c2 = 0; c2 < 2; c2++) leaves.push([wx + a, h + 4 + c2, wz + b]);
          leaves.push([wx, h + 6, wz]);
        } else if (r > 0.55) grass.push([wx + (hash(wz, wx) - 0.5) * 0.6, h + 0.85, wz, r * 6.28]);
      }
    }
  return { blocks, trunks, leaves, grass };
}
