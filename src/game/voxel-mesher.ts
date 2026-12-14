import * as THREE from "three";
import { CHUNK, columnVoxels, isSolid } from "./terrain";

export type ChunkMesh = {
  key: string;
  cx: number;
  cz: number;
  geometry: THREE.BufferGeometry;
};

// The six faces of a unit cube, precomputed: an outward normal and four corners
// wound counter-clockwise as seen from outside. The corner order follows the
// right-hand rule around (u, v) = (axis+1, axis+2), which is what makes the
// normals agree with the winding without a per-face special case.
const FACES = [0, 1, 2].flatMap((axis) =>
  [1, -1].map((sign) => {
    const u = (axis + 1) % 3;
    const v = (axis + 2) % 3;
    const corners: [number, number][] = [
      [-0.5, -0.5],
      [0.5, -0.5],
      [0.5, 0.5],
      [-0.5, 0.5],
    ];
    if (sign < 0) corners.reverse();
    const normal = [0, 0, 0];
    normal[axis] = sign;
    return {
      axis,
      sign,
      normal: normal as [number, number, number],
      corners: corners.map(([a, b]) => {
        const p = [0, 0, 0];
        p[axis] = sign * 0.5;
        p[u] = a;
        p[v] = b;
        return p as [number, number, number];
      }),
    };
  }),
);

const FACE_INDICES = [0, 1, 2, 0, 2, 3];
const FACE_UVS = [0, 0, 1, 0, 1, 1, 0, 1];

// Faces are culled against the analytic world rather than against the chunk's own
// voxel list, so neighbouring chunks do not leave a seam of doubled faces on
// their shared border.
export function buildChunkGeometry(cx: number, cz: number): THREE.BufferGeometry {
  const positions: number[] = [],
    normals: number[] = [],
    uvs: number[] = [],
    colors: number[] = [],
    indices: number[] = [];
  const color = new THREE.Color();
  const originX = cx * CHUNK,
    originZ = cz * CHUNK;

  for (let x = originX; x < originX + CHUNK; x++)
    for (let z = originZ; z < originZ + CHUNK; z++)
      for (const [y, packed] of columnVoxels(x, z)) {
        color.setHex(packed);
        for (const face of FACES) {
          const nx = x + face.normal[0],
            ny = y + face.normal[1],
            nz = z + face.normal[2];
          if (isSolid(nx, ny, nz)) continue;
          const base = positions.length / 3;
          for (const corner of face.corners) {
            positions.push(x + corner[0], y + corner[1], z + corner[2]);
            normals.push(...face.normal);
            colors.push(color.r, color.g, color.b);
          }
          uvs.push(...FACE_UVS);
          for (const i of FACE_INDICES) indices.push(base + i);
        }
      }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
  geometry.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  geometry.setIndex(indices);
  geometry.computeBoundingSphere();
  return geometry;
}

export function buildChunkMesh(cx: number, cz: number): ChunkMesh {
  return { key: `${cx}:${cz}`, cx, cz, geometry: buildChunkGeometry(cx, cz) };
}
