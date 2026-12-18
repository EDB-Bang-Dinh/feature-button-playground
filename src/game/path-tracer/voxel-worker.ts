/// <reference lib="webworker" />
import { WINDOW, nearestTorches } from "../terrain";
import { buildSurfaceMap, buildVoxelDistanceField, buildVoxelWindow } from "./voxel-volume";

export type WindowRequest = { id: number; originX: number; originZ: number };
export type WindowReply = {
  id: number;
  originX: number;
  originZ: number;
  volume: Uint8Array;
  dist: Uint16Array;
  surface: Uint8Array;
  torches: [number, number][];
};

// The distance field of a full window costs a few hundred milliseconds, which is
// far too long to spend inside a frame. The window is rebuilt here instead, and the
// tracer keeps drawing the previous one until this replies. The surface map travels
// with the volume so rain particles collide with the same geometry the rays hit.
self.onmessage = (event: MessageEvent<WindowRequest>) => {
  const { id, originX, originZ } = event.data;
  const built = buildVoxelWindow(originX, originZ);
  const dist = buildVoxelDistanceField(built.solid);
  const surface = buildSurfaceMap(built.solid);
  const torches = nearestTorches(originX + WINDOW / 2, originZ + WINDOW / 2);
  const reply: WindowReply = {
    id,
    originX,
    originZ,
    volume: built.volume,
    dist,
    surface,
    torches,
  };
  (self as unknown as Worker).postMessage(reply, [
    built.volume.buffer,
    dist.buffer,
    surface.buffer,
  ]);
};
