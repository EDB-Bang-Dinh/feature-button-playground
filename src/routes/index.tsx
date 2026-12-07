import { createFileRoute } from "@tanstack/react-router";
import { Canvas, useThree } from "@react-three/fiber";
import { Suspense, useEffect, useRef } from "react";
import { FpsCounter } from "@/game/FpsCounter";
import { World } from "@/game/World";
import { Panel } from "@/game/Panel";
import { useGame, usePTStats } from "@/game/settings";

const PT_STATUS: Record<string, string> = {
  building: "khởi động",
  settling: "ổn định",
  active: "tích lũy",
  error: "lỗi",
  disabled: "tắt",
};

function FpsLock() {
  const { invalidate } = useThree();
  useEffect(() => {
    let handle: number;
    let lastTime = performance.now();
    const interval = 1000 / 60;

    const loop = (now: number) => {
      handle = requestAnimationFrame(loop);
      const delta = now - lastTime;
      if (delta >= interval) {
        lastTime = now - (delta % interval);
        invalidate();
      }
    };
    handle = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(handle);
  }, [invalidate]);
  return null;
}

function PtSamplesBadge() {
  const pathTracing = useGame((s) => s.pathTracing);
  const status = useGame((s) => s.pathTracingStatus);
  const samples = usePTStats((s) => s.samples);
  const mode = useGame((s) => s.ptMode);
  if (!pathTracing) return null;
  const ray = mode === "ray";
  return (
    <div className="flex items-center gap-2 rounded-md border border-white/15 bg-slate-950/60 px-3 py-2 font-mono text-xs text-white shadow-lg backdrop-blur-md">
      <span className="text-sky-300">{ray ? "RT" : "PT"}</span>
      {ray ? (
        <span>
          1 <span className="text-white/50">khung</span>
        </span>
      ) : (
        <span>
          {samples} <span className="text-white/50">mẫu</span>
        </span>
      )}
      <span className="text-white/40">·</span>
      <span className="text-white/70">{ray ? "hoàn chỉnh" : (PT_STATUS[status] ?? status)}</span>
    </div>
  );
}

export const Route = createFileRoute("/")({
  ssr: false,
  head: () => ({
    meta: [
      { title: "Voxel Shader — Path Tracing thời gian thực" },
      {
        name: "description",
        content:
          "Thế giới voxel với phản chiếu path tracing đa lần nảy, ánh sáng môi trường và bảng điều khiển shader.",
      },
      { property: "og:title", content: "Voxel Shader — Path Tracing thời gian thực" },
      {
        property: "og:description",
        content:
          "Khám phá thế giới voxel với phản chiếu path tracing, ánh sáng môi trường và nước vật lý.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Game,
});

function Game() {
  const fpsDisplayRef = useRef<HTMLSpanElement>(null);

  return (
    <div className="relative h-screen w-screen overflow-hidden bg-background">
      <Canvas
        shadows="soft"
        frameloop="demand"
        camera={{ position: [10, 9.5, -10], rotation: [-0.1, 0, 0], fov: 78, far: 2000 }}
        gl={{ antialias: true, powerPreference: "high-performance" }}
        onCreated={({ gl }) =>
          gl.domElement.parentElement?.parentElement?.setAttribute("data-scene-ready", "1")
        }
      >
        <Suspense fallback={null}>
          <FpsLock />
          <FpsCounter displayRef={fpsDisplayRef} />
          <World />
        </Suspense>
      </Canvas>
      <div className="pointer-events-none absolute left-4 top-4 z-10 flex flex-col items-start gap-2">
        <div className="flex items-center gap-2 rounded-md border border-white/15 bg-slate-950/60 px-3 py-2 font-mono text-xs text-white shadow-lg backdrop-blur-md">
          <span className="text-emerald-300">FPS</span>
          <span ref={fpsDisplayRef}>--</span>
        </div>
        <PtSamplesBadge />
      </div>
      <div
        aria-hidden="true"
        className="pointer-events-none absolute left-1/2 top-1/2 flex size-4 -translate-x-1/2 -translate-y-1/2 items-center justify-center text-white/90 drop-shadow-[0_1px_3px_rgba(0,0,0,0.9)]"
      >
        <span className="absolute h-3 w-px bg-white/90" />
        <span className="absolute h-px w-3 bg-white/90" />
      </div>
      <div className="pointer-events-none absolute bottom-4 left-4 rounded-md border border-white/20 bg-black/45 px-3 py-2 text-xs text-white/90 backdrop-blur-sm">
        Nhấp vào cảnh để bắt đầu · WASD di chuyển · Shift chạy · ←→ xoay · Space nhảy · chuột xoay
        góc nhìn (kéo chuột nếu trình duyệt chặn pointer lock)
      </div>
      <Panel />
    </div>
  );
}
