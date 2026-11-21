import { useState } from "react";
import { Switch } from "@/components/ui/switch";
import { Slider } from "@/components/ui/slider";
import { GROUPS, PRESETS, useGame, type Settings } from "./settings";

const WEATHER: Record<string, string> = { clear: "Nắng", rain: "Mưa", storm: "Bão", snow: "Tuyết" };

export function Panel() {
  const s = useGame();
  const [open, setOpen] = useState(true);
  const [tab, setTab] = useState(0);
  const g = GROUPS[tab]!;
  return (
    <div className="pointer-events-none absolute inset-0 flex justify-end p-3">
      <div className="pointer-events-auto flex max-h-full w-[320px] max-w-[92vw] flex-col gap-2">
        <button onClick={() => setOpen(!open)} className="panel-chip self-end">{open ? "Ẩn bảng ✕" : "⚙ Shader Settings"}</button>
        {open && (
          <div className="panel flex min-h-0 flex-col">
            <div className="border-b border-border p-3">
              <h1 className="font-display text-lg text-primary">VOXEL SHADER</h1>
              <p className="mb-2 text-xs text-muted-foreground">Kéo chuột để xoay · cuộn để zoom</p>
              <select className="panel-input w-full" value="" onChange={(e) => e.target.value && s.preset(e.target.value)}>
                <option value="">— Chọn chế độ shader —</option>
                {Object.keys(PRESETS).map((p) => <option key={p} value={p}>{p}</option>)}
              </select>
            </div>
            <div className="flex flex-wrap gap-1 border-b border-border p-2">
              {GROUPS.map((x, i) => <button key={x.name} onClick={() => setTab(i)} className={i === tab ? "panel-tab panel-tab-on" : "panel-tab"}>{x.name}</button>)}
            </div>
            <div className="min-h-0 flex-1 space-y-3 overflow-y-auto p-3">
              {g.ctl.map((c) => {
                const v = s[c.k];
                const set = (val: Settings[keyof Settings]) => s.set({ [c.k]: val } as Partial<Settings>);
                return (
                  <label key={c.k} className="block text-sm text-foreground">
                    <div className="mb-1 flex items-center justify-between gap-2">
                      <span>{c.label}</span>
                      {c.t === "bool" && <Switch checked={v as boolean} onCheckedChange={set} />}
                      {c.t === "num" && <span className="font-mono text-xs text-primary">{(v as number).toFixed(c.step < 0.01 ? 3 : c.step < 1 ? 2 : 0)}</span>}
                      {c.t === "color" && <input type="color" value={v as string} onChange={(e) => set(e.target.value)} className="h-7 w-10 cursor-pointer bg-transparent" />}
                    </div>
                    {c.t === "num" && <Slider min={c.min} max={c.max} step={c.step} value={[v as number]} onValueChange={(a) => set(a[0]!)} />}
                    {c.t === "select" && (
                      <div className="grid grid-cols-4 gap-1">
                        {c.opts.map((o) => <button key={o} type="button" onClick={() => set(o)} className={v === o ? "panel-tab panel-tab-on" : "panel-tab"}>{WEATHER[o] ?? o}</button>)}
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
