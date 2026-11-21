import { createFileRoute } from "@tanstack/react-router";
import { Canvas } from "@react-three/fiber";
import { Suspense } from "react";
import { World } from "@/game/World";
import { Panel } from "@/game/Panel";

export const Route = createFileRoute("/")({
  ssr: false,
  head: () => ({
    meta: [
      { title: "Voxel Shader — Thế giới khối với shader chân thực" },
      { name: "description", content: "Thế giới voxel với ánh sáng động, nước, mây, thời tiết và bảng chỉnh từng hiệu ứng shader." },
      { property: "og:title", content: "Voxel Shader — Thế giới khối với shader chân thực" },
      { property: "og:description", content: "Chỉnh từng hiệu ứng: bóng đổ, nước, mây, thời tiết, bloom, god rays." },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Game,
});

function Game() {
  return (
    <div className="relative h-screen w-screen overflow-hidden bg-background">
      <Canvas shadows="percentage" camera={{ position: [30, 22, 30], fov: 55, far: 2000 }} gl={{ antialias: false, powerPreference: "high-performance" }}
        onCreated={({ gl }) => gl.domElement.parentElement?.parentElement?.setAttribute("data-scene-ready", "1")}>
        <Suspense fallback={null}><World /></Suspense>
      </Canvas>
      <Panel />
    </div>
  );
}
