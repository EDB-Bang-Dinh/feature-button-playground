declare module "three-mesh-bvh/worker" {
  import type { BufferGeometry } from "three";
  import type { MeshBVH, MeshBVHOptions } from "three-mesh-bvh";

  export class GenerateMeshBVHWorker {
    generate(geometry: BufferGeometry, options?: MeshBVHOptions): Promise<MeshBVH>;
    dispose(): void;
  }
}
