import { useState } from "react";
import { Switch } from "@/components/ui/switch";
import { Slider } from "@/components/ui/slider";
import { GROUPS, PRESETS, useGame, usePTStats, type Settings } from "./settings";

const WEATHER: Record<string, string> = { clear: "Nắng", rain: "Mưa", storm: "Bão", snow: "Tuyết" };
const PATH_TRACING_UNSUPPORTED: ReadonlySet<keyof Settings> = new Set([
  "daySpeed",
  "scattering",
  "mie",
  "shadows",
  "shadowRes",
  "shadowDistance",
  "shadowSoftness",
  "waterResolution",
  "waterSegments",
  "rainRipples",
  "fog",
  "fogDensity",
  "clouds",
  "cloudDensity",
  "cloudSpeed",
  "cloudHeight",
  "cloudBrightness",
  "stars",
  "weather",
  "particleDensity",
  "lightning",
  "grassAnim",
  "windStrength",
  "leafAnim",
  "fireflies",
  "torchFlicker",
  "ao",
  "aoIntensity",
  "dof",
  "dofFocus",
  "chroma",
  "chromaAmount",
  "vignette",
  "vignetteAmount",
  "grain",
  "grainAmount",
  "tonemap",
  "contrast",
  "saturation",
  "hue",
]);

export function Panel() {
  const s = useGame();
  const samples = usePTStats((st) => st.samples);
  const [open, setOpen] = useState(true);
  const [tab, setTab] = useState(0);
  const g = GROUPS[tab]!;
  const pathTracingMessage =
    s.pathTracingStatus === "error"
      ? "Path tracing không khả dụng; ứng dụng đã quay về render thường."
      : s.pathTracing
        ? s.ptMode === "ray"
          ? "Ray tracing: mỗi khung hình đã là hình hoàn chỉnh, không nhiễu hạt."
          : s.pathTracingStatus === "building"
            ? "Đang khởi động path tracer…"
            : s.pathTracingStatus === "settling"
              ? "Path tracing đang chờ hình ổn định; đang hiển thị ảnh xem trước."
              : "Path tracing đang tích lũy mẫu."
        : "Render thường";

  return (
    <div className="pointer-events-none absolute inset-0 flex justify-end p-3">
      <div className="pointer-events-auto flex max-h-full w-[320px] max-w-[92vw] flex-col gap-2">
        <button onClick={() => setOpen(!open)} className="panel-chip self-end">
          {open ? "Ẩn bảng ✕" : "⚙ Shader Settings"}
        </button>
        {open && (
          <div className="panel flex min-h-0 flex-col">
            <div className="border-b border-border p-3">
              <h1 className="font-display text-lg text-primary">VOXEL SHADER</h1>
              <p className="mb-2 text-xs text-muted-foreground">Kéo chuột để xoay · cuộn để zoom</p>
              <select
                className={`panel-input w-full ${s.pathTracing ? "opacity-50" : ""}`}
                disabled={s.pathTracing}
                value=""
                onChange={(e) => e.target.value && s.preset(e.target.value)}
              >
                <option value="">— Chọn chế độ shader —</option>
                {Object.keys(PRESETS).map((p) => (
                  <option key={p} value={p}>
                    {p}
                  </option>
                ))}
              </select>
              <p
                role="status"
                aria-live="polite"
                className={`mt-2 text-[11px] ${s.pathTracingStatus === "error" ? "text-amber-300" : "text-emerald-300"}`}
              >
                {pathTracingMessage}
              </p>
              {s.pathTracing && (
                <div className="mt-2">
                  {s.ptMode === "ray" ? (
                    <p className="text-[11px] leading-relaxed text-muted-foreground">
                      Ray tracing tất định: không có bước tích lũy mẫu, mỗi khung hình là ảnh
                      hoàn chỉnh.
                    </p>
                  ) : (
                    <>
                      <div className="mb-1 flex items-center justify-between text-[11px] text-muted-foreground">
                        <span>Samples</span>
                        <span className="font-mono text-primary">
                          {samples} / {s.ptMaxSamples}
                        </span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-muted">
                        <div
                          className="h-full bg-primary transition-[width] duration-100"
                          style={{
                            width: `${Math.min(100, (samples / Math.max(1, s.ptMaxSamples)) * 100)}%`,
                          }}
                        />
                      </div>
                    </>
                  )}
                </div>
              )}
              {s.pathTracing && (
                <p className="mt-1 text-[10px] leading-relaxed text-muted-foreground">
                  {s.ptMode === "ray"
                    ? "Chuyển sang Path tracing trong tab Hậu kỳ để so sánh; các mục không tương thích sẽ bị khóa."
                    : "Khi máy quay dừng, path tracing sẽ tự hội tụ lại; các mục không tương thích sẽ bị khóa."}
                </p>
              )}
            </div>
            <div className="flex flex-wrap gap-1 border-b border-border p-2">
              {GROUPS.map((x, i) => (
                <button
                  key={x.name}
                  onClick={() => setTab(i)}
                  className={i === tab ? "panel-tab panel-tab-on" : "panel-tab"}
                >
                  {x.name}
                </button>
              ))}
            </div>
            <div className="min-h-0 flex-1 space-y-3 overflow-y-auto p-3">
              {g.ctl.map((c) => {
                const v = s[c.k];
                const disabled = s.pathTracing && PATH_TRACING_UNSUPPORTED.has(c.k);
                const set = (val: Settings[keyof Settings]) => {
                  if (c.k === "pathTracing") s.setPathTracingStatus(val ? "building" : "disabled");
                  s.set({ [c.k]: val } as Partial<Settings>);
                };
                return (
                  <label
                    key={c.k}
                    className={`block text-sm text-foreground ${disabled ? "opacity-45" : ""}`}
                  >
                    <div className="mb-1 flex items-center justify-between gap-2">
                      <span>{c.label}</span>
                      {c.t === "bool" && (
                        <Switch checked={v as boolean} disabled={disabled} onCheckedChange={set} />
                      )}
                      {c.t === "num" && (
                        <span className="font-mono text-xs text-primary">
                          {(v as number).toFixed(c.step < 0.01 ? 3 : c.step < 1 ? 2 : 0)}
                        </span>
                      )}
                      {c.t === "color" && (
                        <input
                          type="color"
                          value={v as string}
                          disabled={disabled}
                          onChange={(e) => set(e.target.value)}
                          className="h-7 w-10 cursor-pointer bg-transparent"
                        />
                      )}
                    </div>
                    {c.t === "num" && (
                      <Slider
                        min={c.min}
                        max={c.max}
                        step={c.step}
                        value={[v as number]}
                        disabled={disabled}
                        onValueChange={(a) => set(a[0]!)}
                      />
                    )}
                    {c.t === "select" && (
                      <div className="grid grid-cols-4 gap-1">
                        {c.opts.map((o) => (
                          <button
                            key={o}
                            type="button"
                            disabled={disabled}
                            onClick={() => set(o)}
                            className={v === o ? "panel-tab panel-tab-on" : "panel-tab"}
                          >
                            {c.labels?.[o] ?? WEATHER[o] ?? o}
                          </button>
                        ))}
                      </div>
                    )}
                  </label>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
