import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { buildTerrainChunks } from "../game/voxel-mesher";

describe("buildTerrainChunks", () => {
  it("omits the shared faces between adjacent voxels", () => {
    const blocks: [number, number, number, THREE.Color][] = [
      [0, 0, 0, new THREE.Color("#55aa33")],
      [1, 0, 0, new THREE.Color("#55aa33")],
    ];

    const chunks = buildTerrainChunks(blocks);

    expect(chunks).toHaveLength(1);
    expect(chunks[0]?.geometry.getAttribute("position").count).toBe(10 * 6);
    chunks.forEach(({ geometry }) => geometry.dispose());
  });

  it("culls shared faces across chunk boundaries", () => {
    const blocks: [number, number, number, THREE.Color][] = [
      [11, 0, 0, new THREE.Color("#55aa33")],
      [12, 0, 0, new THREE.Color("#55aa33")],
    ];

    const chunks = buildTerrainChunks(blocks);

    expect(chunks).toHaveLength(2);
    expect(
      chunks.reduce((sum, chunk) => sum + chunk.geometry.getAttribute("position").count, 0),
    ).toBe(10 * 6);
    chunks.forEach(({ geometry }) => geometry.dispose());
  });
});
