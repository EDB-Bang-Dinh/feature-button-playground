import * as THREE from "three";

// The world is generated per chunk instead of being one fixed island, so the
// player can walk forever. Everything below is a pure function of integer
// coordinates, which is what makes the chunks reproducible from any direction.
export const CHUNK = 12;
export const WATER = 4.5;

// Side of the voxel window the ray tracer marches, and the world y range it
// covers. The window follows the player; its size is baked into the shaders.
export const WINDOW = 72;
export const WINDOW_Y = 32;
export const WINDOW_Y_BELOW = 8;
export const TORCH_COUNT = 5;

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

const SAND = 0xd8c58a;
const SNOW = 0xf2f4f7;
const ROCK = 0x8a8a8a;
const GRASS = 0x5fa83b;
const DIRT = 0x7a5534;
const STONE = 0x7c7c7c;
const TRUNK = 0x5b3d22;
// Exported because the voxel window marks this colour's cells with a spare alpha so
// the ray tracer can tell a swaying canopy from static ground.
export const LEAF = 0x3f8a2c;

const columnLow = (x: number, z: number) =>
  Math.min(height(x, z), height(x + 1, z), height(x - 1, z), height(x, z + 1), height(x, z - 1)) -
  1;

const treeColumns = new Map<number, boolean>();
const treeKey = (x: number, z: number) => (x + 32768) * 65536 + (z + 32768);

// A column grows a tree when its own hash says so and the ground is between the
// water line and the snowline. Cached because every neighbour lookup needs it.
export function isTreeColumn(x: number, z: number): boolean {
  const key = treeKey(x, z);
  const hit = treeColumns.get(key);
  if (hit !== undefined) return hit;
  const h = height(x, z);
  const value = h > WATER + 1 && h < 10 && hash(x, z) < 0.025;
  treeColumns.set(key, value);
  if (treeColumns.size > 200000) treeColumns.clear();
  return value;
}

// Packed color of the voxel at a world coordinate, or null for air. Grass blades
// and torches are decoration rather than geometry, so they are not here.
export function blockAt(x: number, y: number, z: number): number | null {
  const h = height(x, z);
  if (y <= h) {
    if (y < Math.max(columnLow(x, z), h - 4)) return null;
    if (y === h) return h <= WATER + 0.5 ? SAND : h > 12 ? SNOW : h > 10 ? ROCK : GRASS;
    return y > h - 2 && h > WATER + 0.5 && h <= 10 ? DIRT : STONE;
  }
  if (y > h + 6) return null;
  if (isTreeColumn(x, z) && y <= h + 3) return TRUNK;
  // The canopy is a 3x3 slab two layers high on top of the trunk, plus one block
  // above it. A neighbour's canopy reaches into this column, so the eight
  // surrounding columns have to be consulted too.
  for (let dz = -1; dz <= 1; dz++)
    for (let dx = -1; dx <= 1; dx++) {
      const tx = x + dx,
        tz = z + dz;
      if (!isTreeColumn(tx, tz)) continue;
      const th = height(tx, tz);
      if (y === th + 4 || y === th + 5) return LEAF;
      if (dx === 0 && dz === 0 && y === th + 6) return LEAF;
    }
  return null;
}

export const isSolid = (x: number, y: number, z: number) => blockAt(x, y, z) !== null;

// Every solid voxel of one column, as [world y, packed color]. Same rule as
// blockAt, grouped by column so the ground height of a column is computed once
// instead of once per layer when a whole window is filled.
export function columnVoxels(x: number, z: number): [number, number][] {
  const out: [number, number][] = [];
  const h = height(x, z);
  const bottom = Math.max(columnLow(x, z), h - 4);
  for (let y = bottom; y <= h + 6; y++) {
    const packed = blockAt(x, y, z);
    if (packed !== null) out.push([y, packed]);
  }
  return out;
}

export type VoxelBlock = [x: number, y: number, z: number, color: THREE.Color];

export type ChunkContent = {
  cx: number;
  cz: number;
  blocks: VoxelBlock[];
  trunks: number[][];
  leaves: number[][];
  grass: number[][];
  torches: [number, number][];
};

const colorCache = new Map<number, THREE.Color>();
const toColor = (packed: number) => {
  let c = colorCache.get(packed);
  if (!c) {
    c = new THREE.Color(packed);
    colorCache.set(packed, c);
  }
  return c;
};

export function buildChunk(cx: number, cz: number): ChunkContent {
  const blocks: VoxelBlock[] = [],
    trunks: number[][] = [],
    leaves: number[][] = [],
    grass: number[][] = [],
    torches: [number, number][] = [];
  const originX = cx * CHUNK,
    originZ = cz * CHUNK;

  for (let x = originX; x < originX + CHUNK; x++)
    for (let z = originZ; z < originZ + CHUNK; z++) {
      const h = height(x, z);
      const bottom = Math.max(columnLow(x, z), h - 4);
      for (let y = bottom; y <= h; y++) {
        const packed = blockAt(x, y, z);
        if (packed !== null) blocks.push([x, y, z, toColor(packed)]);
      }
      const r = hash(x, z);
      if (isTreeColumn(x, z)) {
        for (let t = 1; t <= 4; t++) trunks.push([x, h + t, z]);
        for (let a = -1; a <= 1; a++)
          for (let b = -1; b <= 1; b++)
            for (let c = 0; c < 2; c++) leaves.push([x + a, h + 4 + c, z + b]);
        leaves.push([x, h + 6, z]);
      } else if (h > WATER + 1 && h < 10 && r > 0.55) {
        grass.push([x + (hash(z, x) - 0.5) * 0.6, h + 0.85, z, r * 6.28]);
      }
    }

  // One torch per chunk at most, on dry ground, so the night lights keep coming
  // however far the player walks.
  const spot = hash(cx * 12.9898 + 4.1, cz * 78.233 + 9.7);
  if (spot < 0.34) {
    const tx = originX + 1 + Math.floor(hash(cx * 3.7, cz + 11.3) * (CHUNK - 2));
    const tz = originZ + 1 + Math.floor(hash(cx + 5.1, cz * 2.3) * (CHUNK - 2));
    const th = height(tx, tz);
    if (th > WATER + 0.5 && !isTreeColumn(tx, tz)) torches.push([tx, tz]);
  }

  return { cx, cz, blocks, trunks, leaves, grass, torches };
}

const chunkCache = new Map<string, ChunkContent>();
const CACHE_LIMIT = 160;

export function getChunk(cx: number, cz: number): ChunkContent {
  const key = `${cx}:${cz}`;
  const hit = chunkCache.get(key);
  if (hit) {
    // Re-insert so the Map order tracks recency, and the oldest entries are the
    // ones dropped when the cache fills up.
    chunkCache.delete(key);
    chunkCache.set(key, hit);
    return hit;
  }
  const chunk = buildChunk(cx, cz);
  chunkCache.set(key, chunk);
  if (chunkCache.size > CACHE_LIMIT) {
    const oldest = chunkCache.keys().next().value;
    if (oldest !== undefined) chunkCache.delete(oldest);
  }
  return chunk;
}

export const chunkIndex = (world: number) => Math.floor(world / CHUNK);

// Chunks whose columns fall inside the window that starts at `min` and spans
// `span` world units.
export const chunkRange = (min: number, span: number) => {
  const first = Math.floor(min / CHUNK);
  const last = Math.floor((min + span - 1) / CHUNK);
  return [first, last] as const;
};

// The window is anchored to the middle of a chunk, so it only moves when the
// player crosses a chunk boundary but still stays within half a chunk of centred.
// Anchoring on the chunk's first coordinate instead would leave the player 12 units
// off, and the terrain ahead of them would run out sooner than the terrain behind.
export const windowOrigin = (world: number) => chunkIndex(world) * CHUNK + CHUNK / 2 - WINDOW / 2;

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

// The torches closest to a point, so the fixed-size uniform array always holds
// the lights that can actually reach the view.
export function nearestTorches(x: number, z: number, count = TORCH_COUNT) {
  const cx = chunkIndex(x),
    cz = chunkIndex(z);
  const found: { pos: [number, number]; d2: number }[] = [];
  for (let dz = -2; dz <= 2; dz++)
    for (let dx = -2; dx <= 2; dx++)
      for (const [tx, tz] of getChunk(cx + dx, cz + dz).torches)
        found.push({ pos: [tx, tz], d2: (tx - x) ** 2 + (tz - z) ** 2 });
  found.sort((a, b) => a.d2 - b.d2);
  return found.slice(0, count).map((f) => f.pos);
}
