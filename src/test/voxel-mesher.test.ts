import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { isSolid } from "../game/terrain";
import { buildChunkMesh } from "../game/voxel-mesher";

type Face = { center: THREE.Vector3; normal: THREE.Vector3 };

// The mesher pushes the four corners of a face next to each other, so groups of
// four vertices are one quad.
function facesOf(geometry: THREE.BufferGeometry): Face[] {
  const position = geometry.getAttribute("position") as THREE.BufferAttribute;
  const normal = geometry.getAttribute("normal") as THREE.BufferAttribute;
  expect(position.count % 4).toBe(0);
  const out: Face[] = [];
  for (let f = 0; f < position.count; f += 4) {
    const center = new THREE.Vector3();
    for (let i = 0; i < 4; i++)
      center.add(new THREE.Vector3().fromBufferAttribute(position, f + i));
    center.divideScalar(4);
    out.push({ center, normal: new THREE.Vector3().fromBufferAttribute(normal, f) });
  }
  return out;
}

describe("buildChunkMesh", () => {
  it("only emits faces whose neighbour cell is air", () => {
    const chunk = buildChunkMesh(0, 0);
    const faces = facesOf(chunk.geometry);
    expect(faces.length).toBeGreaterThan(0);
    for (const { center, normal } of faces) {
      const voxel = center.clone().addScaledVector(normal, -0.5);
      const neighbour = voxel.clone().add(normal);
      expect(
        isSolid(Math.round(neighbour.x), Math.round(neighbour.y), Math.round(neighbour.z)),
        `face at ${voxel.toArray().join(",")} is covered`,
      ).toBe(false);
    }
    chunk.geometry.dispose();
  });

  it("does not double the faces on a shared chunk border", () => {
    const a = buildChunkMesh(0, 0);
    const b = buildChunkMesh(1, 0);
    // A border face would sit at the same world position in both meshes, once with
    // +x and once with -x. Culling against the analytic world prevents that.
    const centers = new Set<string>();
    let duplicates = 0;
    for (const chunk of [a, b])
      for (const { center } of facesOf(chunk.geometry)) {
        const key = `${center.x.toFixed(2)},${center.y.toFixed(2)},${center.z.toFixed(2)}`;
        if (centers.has(key)) duplicates++;
        centers.add(key);
      }
    expect(duplicates).toBe(0);
    a.geometry.dispose();
    b.geometry.dispose();
  });

  it("covers the top of the ground with upward faces", () => {
    const chunk = buildChunkMesh(0, 0);
    const up = facesOf(chunk.geometry).filter((f) => f.normal.y > 0.5);
    expect(up.length).toBeGreaterThan(0);
    for (const { center } of up) expect(center.y).toBeGreaterThan(0);
    chunk.geometry.dispose();
  });
});
