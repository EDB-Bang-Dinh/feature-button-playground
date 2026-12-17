import { describe, expect, it } from "vitest";
import { CHUNK, LEAF, WINDOW, WINDOW_Y_BELOW, columnVoxels, windowOrigin } from "../game/terrain";
import { VOXEL_GRID, buildVoxelWindow, gridOrigin } from "../game/path-tracer/voxel-volume";

const { x: GX, y: GY, z: GZ } = VOXEL_GRID;
const cell = (x: number, y: number, z: number) => (z * GY + y) * GX + x;

// The shader finds a cell with floor(world - uGridOrigin) and assumes a voxel fills
// the unit cube centred on its integer world coordinate. The window builder has to
// agree with that, or the terrain renders shifted by half a block.
describe("buildVoxelWindow", () => {
  const originX = -18;
  const originZ = 6;
  const built = buildVoxelWindow(originX, originZ);
  const o = gridOrigin(originX, originZ);

  it("stores every voxel in the cell the shader will read it from", () => {
    let filled = 0;
    let canopies = 0;
    for (let gz = 0; gz < GZ; gz++)
      for (let gx = 0; gx < GX; gx++)
        for (const [wy, packed] of columnVoxels(originX + gx, originZ + gz)) {
          const gy = wy + WINDOW_Y_BELOW;
          if (gy < 0 || gy >= GY) continue;
          // A voxel fills the unit cube centred on its integer world coordinate, so
          // the cell holding it is the one its centre falls in.
          const fx = Math.floor(originX + gx - o.x);
          const fy = Math.floor(wy - o.y);
          const fz = Math.floor(originZ + gz - o.z);
          expect([fx, fy, fz]).toEqual([gx, gy, gz]);
          const i = cell(gx, gy, gz) * 4;
          const alpha = built.volume[i + 3]!;
          // Alpha is the traversal's solidity test. A canopy cell is marked with the
          // one spare step below opaque so the wind can move leaves and nothing else.
          expect(alpha).toBe(packed === LEAF ? 254 : 255);
          expect(alpha / 255).toBeGreaterThan(0.5);
          if (packed === LEAF) canopies++;
          expect(built.solid[cell(gx, gy, gz)]).toBe(1);
          filled++;
          expect(packed).toBeGreaterThan(0);
        }
    expect(filled).toBeGreaterThan(1000);
    expect(canopies).toBeGreaterThan(0);
  });

  it("leaves the cell above the ground empty", () => {
    expect(built.solid[cell(GX >> 1, GY - 1, GZ >> 1)]).toBe(0);
  });

  it("moves the same terrain with the window", () => {
    const shifted = buildVoxelWindow(originX + 12, originZ + 12);
    let checked = 0;
    for (let gz = 12; gz < GZ; gz++)
      for (let gy = 0; gy < GY; gy++)
        for (let gx = 12; gx < GX; gx++) {
          if (!built.solid[cell(gx, gy, gz)]) continue;
          expect(shifted.solid[cell(gx - 12, gy, gz - 12)]).toBe(1);
          checked++;
        }
    expect(checked).toBeGreaterThan(1000);
  });
});

describe("windowOrigin", () => {
  it("steps by whole chunks and keeps the player near the centre", () => {
    let last = windowOrigin(-60);
    for (let x = -60; x <= 60; x += 0.5) {
      const origin = windowOrigin(x);
      // The window has to contain the player with the same margin on both sides,
      // otherwise the terrain in front runs out before the window is re-centred.
      const centre = origin + WINDOW / 2;
      expect(Math.abs(x - centre)).toBeLessThanOrEqual(CHUNK / 2);
      expect(x).toBeGreaterThanOrEqual(origin);
      expect(x).toBeLessThan(origin + WINDOW);
      if (origin !== last) expect(Math.abs(origin - last)).toBe(CHUNK);
      last = origin;
    }
  });
});
