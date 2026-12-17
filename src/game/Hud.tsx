import { useGame, WEATHER_MODES, type WeatherMode } from "./settings";

const CARD =
  "rounded-md border border-white/15 bg-slate-950/60 px-3 py-2 shadow-lg backdrop-blur-md";
const CHIP_BASE =
  "rounded px-2 py-1 font-mono text-[11px] leading-none transition-colors duration-150 pointer-events-auto";
const CHIP_ON = "bg-primary/25 text-primary ring-1 ring-primary/50";
const CHIP_OFF = "text-white/55 hover:text-white/85 hover:bg-white/10";

// The four parts of the day the label under the clock reports. Dawn and dusk are the
// hours where the sun sits low enough that the warm band on the horizon dominates,
// which is the same thing the shader keys its sunset tint on.
function dayPhase(time: number) {
  const h = ((time % 24) + 24) % 24;
  if (h >= 5 && h < 7) return "Bình minh";
  if (h >= 7 && h < 17) return "Ban ngày";
  if (h >= 17 && h < 19) return "Hoàng hôn";
  return "Ban đêm";
}

function formatClock(time: number) {
  const h = ((time % 24) + 24) % 24;
  const hours = Math.floor(h);
  const minutes = Math.floor((h - hours) * 60);
  return `${String(hours).padStart(2, "0")}:${String(minutes).padStart(2, "0")}`;
}

// 1x is the shipped drift rate: one full day and night in four minutes. 5x exists so a
// viewer can watch a sunset arrive instead of waiting for it.
const SPEEDS: { label: string; value: number; title: string }[] = [
  { label: "Dừng", value: 0, title: "Dừng vòng ngày đêm" },
  { label: "1x", value: 0.1, title: "Trôi tự động (240 giây một ngày)" },
  { label: "5x", value: 0.5, title: "Tua nhanh để ngắm bình minh / hoàng hôn" },
];

export function WeatherWidget() {
  const mode = useGame((s) => s.weatherMode);
  const setWeatherMode = useGame((s) => s.setWeatherMode);
  return (
    <div className={`${CARD} pointer-events-none w-[168px]`}>
      <p className="font-mono text-[9px] uppercase tracking-[0.22em] text-white/40">Thời tiết</p>
      <div className="mt-2 flex gap-1.5">
        {(Object.keys(WEATHER_MODES) as WeatherMode[]).map((key) => (
          <button
            key={key}
            type="button"
            onClick={() => setWeatherMode(key)}
            className={`${CHIP_BASE} ${mode === key ? CHIP_ON : CHIP_OFF}`}
          >
            {WEATHER_MODES[key].label}
          </button>
        ))}
      </div>
    </div>
  );
}

export function ClockWidget() {
  const time = useGame((s) => s.time);
  const daySpeed = useGame((s) => s.daySpeed);
  const set = useGame((s) => s.set);
  const phase = dayPhase(time);
  return (
    <div className={`${CARD} pointer-events-none w-[168px]`}>
      <div className="flex items-baseline justify-between gap-2">
        <span className="font-mono text-lg leading-none text-white tabular-nums">
          {formatClock(time)}
        </span>
        <span className="font-mono text-[10px] text-primary/80">{phase}</span>
      </div>
      <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-white/10">
        <div
          className="h-full rounded-full bg-gradient-to-r from-amber-300/70 via-sky-300/80 to-indigo-400/70"
          style={{ width: `${(time / 24) * 100}%` }}
        />
      </div>
      <div className="mt-2 flex gap-1.5">
        {SPEEDS.map((speed) => (
          <button
            key={speed.label}
            type="button"
            title={speed.title}
            onClick={() => set({ daySpeed: speed.value })}
            className={`${CHIP_BASE} ${Math.abs(daySpeed - speed.value) < 1e-6 ? CHIP_ON : CHIP_OFF}`}
          >
            {speed.label}
          </button>
        ))}
      </div>
    </div>
  );
}
