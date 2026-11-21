import * as THREE from "three";

export type TerrainBlock = [x: number, y: number, z: number, color: THREE.Color];

export type TerrainChunk = {
  key: string;
  geometry: THREE.BufferGeometry;
};

const WORLD_SIZE = 72;
const DEFAULT_CHUNK_SIZE = 12;

export function buildTerrainChunks(
  blocks: TerrainBlock[],
  chunkSize = DEFAULT_CHUNK_SIZE,
): TerrainChunk[] {
  const occupied = new Set(blocks.map(([x, y, z]) => `${x},${y},${z}`));
  const chunkData = new Map<
    string,
    { positions: number[]; normals: number[]; uvs: number[]; colors: number[]; indices: number[] }
  >();
  const cube = new THREE.BoxGeometry();
  const cubePositions = cube.getAttribute("position");
  const cubeNormals = cube.getAttribute("normal");
  const cubeUvs = cube.getAttribute("uv");
  const cubeIndices = cube.getIndex()!;

  for (const [x, y, z, color] of blocks) {
    const chunkX = Math.floor((x + WORLD_SIZE / 2) / chunkSize);
    const chunkZ = Math.floor((z + WORLD_SIZE / 2) / chunkSize);
    const key = `${chunkX}:${chunkZ}`;
    let data = chunkData.get(key);
    if (!data) {
      data = { positions: [], normals: [], uvs: [], colors: [], indices: [] };
      chunkData.set(key, data);
    }

    for (const face of cube.groups) {
      const firstVertex = cubeIndices.getX(face.start);
      const normalX = Math.round(cubeNormals.getX(firstVertex));
      const normalY = Math.round(cubeNormals.getY(firstVertex));
      const normalZ = Math.round(cubeNormals.getZ(firstVertex));
      if (occupied.has(`${x + normalX},${y + normalY},${z + normalZ}`)) continue;

      for (let offset = 0; offset < face.count; offset++) {
        const vertex = cubeIndices.getX(face.start + offset);
        const vertexIndex = data.indices.length;
        data.positions.push(
          cubePositions.getX(vertex) + x,
          cubePositions.getY(vertex) + y,
          cubePositions.getZ(vertex) + z,
        );
        data.normals.push(
          cubeNormals.getX(vertex),
          cubeNormals.getY(vertex),
          cubeNormals.getZ(vertex),
        );
        data.uvs.push(cubeUvs.getX(vertex), cubeUvs.getY(vertex));
        data.colors.push(color.r, color.g, color.b);
        data.indices.push(vertexIndex);
      }
    }
  }

  cube.dispose();

  return Array.from(chunkData, ([key, data]) => {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(data.positions, 3));
    geometry.setAttribute("normal", new THREE.Float32BufferAttribute(data.normals, 3));
    geometry.setAttribute("uv", new THREE.Float32BufferAttribute(data.uvs, 2));
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(data.colors, 3));
    geometry.setIndex(data.indices);
    geometry.computeBoundingSphere();
    return { key, geometry };
  });
}
