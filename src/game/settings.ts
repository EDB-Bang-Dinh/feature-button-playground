import { create } from "zustand";

export type Weather = "clear" | "rain" | "storm" | "snow";
export type PTMode = "path" | "ray";
export type Settings = {
  time: number;
  daySpeed: number;
  sunIntensity: number;
  moonIntensity: number;
  ambient: number;
  scattering: number;
  mie: number;
  exposure: number;
  shadows: boolean;
  shadowRes: number;
  shadowDistance: number;
  shadowSoftness: number;
  water: boolean;
  waveIntensity: number;
  waterOpacity: number;
  waterColor: string;
  reflection: number;
  waterResolution: number;
  waterSegments: number;
  rainRipples: boolean;
  fog: boolean;
  fogDensity: number;
  clouds: boolean;
  cloudDensity: number;
  cloudSpeed: number;
  cloudHeight: number;
  cloudBrightness: number;
  stars: boolean;
  weather: Weather;
  particleDensity: number;
  lightning: boolean;
  grassAnim: boolean;
  windStrength: number;
  leafAnim: boolean;
  fireflies: boolean;
  torches: boolean;
  torchFlicker: number;
  bloom: boolean;
  bloomIntensity: number;
  ao: boolean;
  aoIntensity: number;
  dof: boolean;
  dofFocus: number;
  godrays: boolean;
  chroma: boolean;
  chromaAmount: number;
  vignette: boolean;
  vignetteAmount: number;
  grain: boolean;
  grainAmount: number;
  tonemap: boolean;
  contrast: number;
  saturation: number;
  hue: number;
  dpr: number;
  pathTracing: boolean;
  ptMode: PTMode;
  ptResolutionScale: number;
  ptMaxSamples: number;
  ptMaxBounces: number;
  ptDenoiser: boolean;
  ptAdaptiveRes: boolean;
};

export const DEFAULTS: Settings = {
  time: 17,
  daySpeed: 0,
  sunIntensity: 2.6,
  moonIntensity: 0.35,
  ambient: 0.95,
  scattering: 1,
  mie: 0.003,
  exposure: 0.9,
  shadows: true,
  shadowRes: 2048,
  shadowDistance: 44,
  shadowSoftness: 2.5,
  water: true,
  waveIntensity: 0.65,
  waterOpacity: 0.96,
  waterColor: "#8baec2",
  reflection: 1.4,
  waterResolution: 512,
  waterSegments: 96,
  rainRipples: true,
  fog: true,
  fogDensity: 0.004,
  clouds: true,
  cloudDensity: 0.62,
  cloudSpeed: 0.8,
  cloudHeight: 40,
  cloudBrightness: 1.25,
  stars: true,
  weather: "clear",
  particleDensity: 0.6,
  lightning: true,
  grassAnim: true,
  windStrength: 0.6,
  leafAnim: true,
  fireflies: true,
  torches: true,
  torchFlicker: 0.5,
  bloom: true,
  bloomIntensity: 0.38,
  ao: true,
  aoIntensity: 0.65,
  dof: false,
  dofFocus: 0.02,
  godrays: true,
  chroma: false,
  chromaAmount: 0.0015,
  vignette: true,
  vignetteAmount: 0.35,
  grain: false,
  grainAmount: 0.15,
  tonemap: true,
  contrast: 0.08,
  saturation: 0.16,
  hue: 0,
  dpr: 1.5,
  pathTracing: true,
  ptMode: "ray",
  ptResolutionScale: 1,
  ptMaxSamples: 128,
  ptMaxBounces: 6,
  ptDenoiser: true,
  ptAdaptiveRes: true,
};

export const PRESETS: Record<string, Partial<Settings>> = {
  "Minecraft Shader": {
    ...DEFAULTS,
    time: 17,
    sunIntensity: 2.6,
    ambient: 0.95,
    scattering: 1,
    mie: 0.003,
    exposure: 0.9,
    shadows: true,
    shadowRes: 2048,
    shadowDistance: 50,
    shadowSoftness: 4,
    water: true,
    waveIntensity: 0.58,
    waterOpacity: 0.96,
    waterColor: "#8baec2",
    reflection: 1.4,
    waterResolution: 512,
    waterSegments: 96,
    fog: true,
    fogDensity: 0.004,
    clouds: true,
    bloom: true,
    bloomIntensity: 0.35,
    ao: true,
    aoIntensity: 0.65,
    godrays: true,
    chroma: false,
    vignette: false,
    tonemap: true,
    saturation: 0.08,
    contrast: 0.06,
    dpr: 1.25,
  },
  Performance: {
    pathTracing: false,
    shadows: false,
    ao: false,
    bloom: false,
    dof: false,
    godrays: false,
    clouds: false,
    waterResolution: 128,
    waterSegments: 24,
    particleDensity: 0.25,
    dpr: 0.75,
    grain: false,
    chroma: false,
    ptResolutionScale: 0.6,
    ptMaxSamples: 96,
    ptMaxBounces: 2,
  },
  Balanced: {
    pathTracing: false,
    shadows: true,
    shadowRes: 1024,
    ao: false,
    bloom: true,
    dof: false,
    godrays: false,
    clouds: true,
    waterResolution: 256,
    waterSegments: 40,
    dpr: 1,
    ptResolutionScale: 0.75,
    ptMaxSamples: 128,
    ptMaxBounces: 3,
  },
  "High Quality": {
    shadows: true,
    shadowRes: 2048,
    ao: true,
    bloom: true,
    godrays: true,
    clouds: true,
    waterResolution: 512,
    waterSegments: 96,
    dpr: 1.25,
    ptResolutionScale: 1,
    ptMaxSamples: 256,
    ptMaxBounces: 4,
  },
  "Ultra Realistic": {
    shadows: true,
    shadowRes: 4096,
    shadowSoftness: 4,
    ao: true,
    aoIntensity: 1.2,
    bloom: true,
    godrays: true,
    waterResolution: 768,
    waterSegments: 80,
    dpr: 1.75,
    saturation: 0.1,
    contrast: 0.1,
    ptResolutionScale: 1,
    ptMaxSamples: 512,
    ptMaxBounces: 5,
  },
  "RTX Cinematic": {
    time: 17.2,
    sunIntensity: 2.8,
    ambient: 0.98,
    scattering: 1,
    mie: 0.003,
    exposure: 0.9,
    shadows: true,
    shadowRes: 4096,
    shadowDistance: 42,
    shadowSoftness: 2,
    water: true,
    waterResolution: 1024,
    waterSegments: 96,
    waveIntensity: 0.62,
    waterOpacity: 0.96,
    waterColor: "#8baec2",
    reflection: 1.6,
    fog: true,
    fogDensity: 0.0035,
    clouds: true,
    cloudDensity: 0.55,
    cloudSpeed: 0.75,
    cloudBrightness: 1.2,
    stars: true,
    bloom: true,
    bloomIntensity: 0.4,
    ao: true,
    aoIntensity: 0.8,
    godrays: true,
    dof: false,
    chroma: false,
    vignette: true,
    vignetteAmount: 0.32,
    tonemap: true,
    saturation: 0.12,
    contrast: 0.08,
    dpr: 2,
    ptResolutionScale: 1,
    ptMaxSamples: 512,
    ptMaxBounces: 5,
    ptDenoiser: true,
  },
  Cinematic: {
    dof: true,
    dofFocus: 0.02,
    grain: true,
    vignette: true,
    vignetteAmount: 0.7,
    chroma: true,
    time: 17.6,
    contrast: 0.15,
    saturation: 0.05,
  },
  Fantasy: {
    hue: 0.35,
    saturation: 0.5,
    bloom: true,
    bloomIntensity: 2,
    fireflies: true,
    time: 19,
    godrays: true,
  },
  Vibrant: { saturation: 0.45, contrast: 0.12, time: 11, weather: "clear", bloomIntensity: 1 },
  Natural: {
    saturation: 0,
    contrast: 0,
    hue: 0,
    grain: false,
    chroma: false,
    dof: false,
    time: 10,
    weather: "clear",
  },
  Horror: {
    time: 21.5,
    weather: "storm",
    fogDensity: 0.05,
    saturation: -0.65,
    contrast: 0.25,
    vignetteAmount: 0.9,
    grain: true,
    grainAmount: 0.35,
    torches: true,
  },
  "Realistic Night": {
    time: 23,
    weather: "clear",
    stars: true,
    torches: true,
    fireflies: true,
    moonIntensity: 0.5,
    bloom: true,
  },
};

export type PathTracingStatus = "disabled" | "building" | "settling" | "active" | "error";

// ?preset=Performance | ?pt=0 | ?dpr=1 — cho phép mở bản nhẹ (tắt path tracing)
// mà không phải chỉnh tay trong bảng settings.
function querySettings(): Partial<Settings> {
  if (typeof window === "undefined") return {};
  const params = new URLSearchParams(window.location.search);
  const out: Partial<Settings> = {};
  const presetName = params.get("preset");
  if (presetName && PRESETS[presetName]) Object.assign(out, PRESETS[presetName]);
  const pt = params.get("pt");
  if (pt === "0") out.pathTracing = false;
  if (pt === "1") out.pathTracing = true;
  const mode = params.get("mode");
  if (mode === "ray" || mode === "path") out.ptMode = mode;
  const dpr = Number(params.get("dpr"));
  if (params.has("dpr") && Number.isFinite(dpr) && dpr > 0) out.dpr = dpr;
  return out;
}

const INITIAL = querySettings();

type Store = Settings & {
  pathTracingStatus: PathTracingStatus;
  setPathTracingStatus: (status: PathTracingStatus) => void;
  set: (p: Partial<Settings>) => void;
  preset: (n: string) => void;
};

export const useGame = create<Store>((set) => ({
  ...DEFAULTS,
  ...INITIAL,
  pathTracingStatus: (INITIAL.pathTracing ?? DEFAULTS.pathTracing) ? "building" : "disabled",
  setPathTracingStatus: (pathTracingStatus) => set({ pathTracingStatus }),
  set: (p) => set(p),
  preset: (n) => {
    const next = { ...DEFAULTS, ...PRESETS[n] };
    set({ ...next, pathTracingStatus: next.pathTracing ? "building" : "disabled" });
  },
}));

// Render-time stats kept in a separate store so frequent sample-count updates
// never re-render World (which subscribes to the whole useGame store).
export const usePTStats = create<{ samples: number; setSamples: (n: number) => void }>((set) => ({
  samples: 0,
  setSamples: (samples) => set({ samples }),
}));

export type Ctl =
  | { k: keyof Settings; label: string; t: "bool" }
  | { k: keyof Settings; label: string; t: "num"; min: number; max: number; step: number }
  | { k: keyof Settings; label: string; t: "color" }
  | { k: keyof Settings; label: string; t: "select"; opts: string[]; labels?: Record<string, string> };

export const GROUPS: { name: string; ctl: Ctl[] }[] = [
  {
    name: "Ánh sáng",
    ctl: [
      { k: "time", label: "Giờ trong ngày", t: "num", min: 0, max: 24, step: 0.1 },
      { k: "daySpeed", label: "Tốc độ trôi thời gian", t: "num", min: 0, max: 2, step: 0.05 },
      { k: "sunIntensity", label: "Cường độ mặt trời", t: "num", min: 0, max: 6, step: 0.1 },
      { k: "moonIntensity", label: "Cường độ mặt trăng", t: "num", min: 0, max: 2, step: 0.05 },
      { k: "ambient", label: "Ánh sáng môi trường", t: "num", min: 0, max: 2, step: 0.05 },
      { k: "scattering", label: "Tán xạ Rayleigh", t: "num", min: 0, max: 4, step: 0.1 },
      { k: "mie", label: "Tán xạ Mie", t: "num", min: 0, max: 0.05, step: 0.001 },
      { k: "exposure", label: "Phơi sáng", t: "num", min: 0.2, max: 3, step: 0.05 },
    ],
  },
  {
    name: "Bóng đổ",
    ctl: [
      { k: "shadows", label: "Bật bóng đổ", t: "bool" },
      { k: "shadowRes", label: "Độ phân giải bóng", t: "num", min: 512, max: 4096, step: 512 },
      { k: "shadowDistance", label: "Khoảng cách bóng", t: "num", min: 15, max: 80, step: 1 },
      { k: "shadowSoftness", label: "Độ mềm bóng (PCF)", t: "num", min: 0, max: 8, step: 0.5 },
    ],
  },
  {
    name: "Nước",
    ctl: [
      { k: "water", label: "Bật nước", t: "bool" },
      { k: "waveIntensity", label: "Độ mạnh sóng", t: "num", min: 0, max: 3, step: 0.05 },
      { k: "waterOpacity", label: "Độ đục nước", t: "num", min: 0.1, max: 1, step: 0.05 },
      { k: "reflection", label: "Độ phản chiếu", t: "num", min: 0, max: 2, step: 0.05 },
      {
        k: "waterResolution",
        label: "Độ nét phản chiếu",
        t: "num",
        min: 128,
        max: 1024,
        step: 128,
      },
      { k: "waterSegments", label: "Chi tiết gợn sóng", t: "num", min: 16, max: 128, step: 16 },
      { k: "waterColor", label: "Màu nước", t: "color" },
      { k: "rainRipples", label: "Gợn sóng mưa", t: "bool" },
    ],
  },
  {
    name: "Bầu trời",
    ctl: [
      { k: "fog", label: "Sương mù", t: "bool" },
      { k: "fogDensity", label: "Mật độ sương", t: "num", min: 0, max: 0.08, step: 0.001 },
      { k: "clouds", label: "Mây", t: "bool" },
      { k: "cloudDensity", label: "Mật độ mây", t: "num", min: 0, max: 1, step: 0.01 },
      { k: "cloudSpeed", label: "Tốc độ mây", t: "num", min: 0, max: 5, step: 0.1 },
      { k: "cloudHeight", label: "Độ cao mây", t: "num", min: 20, max: 90, step: 1 },
      { k: "cloudBrightness", label: "Độ sáng mây", t: "num", min: 0.2, max: 2, step: 0.05 },
      { k: "stars", label: "Bầu trời sao", t: "bool" },
    ],
  },
  {
    name: "Thời tiết",
    ctl: [
      { k: "weather", label: "Thời tiết", t: "select", opts: ["clear", "rain", "storm", "snow"] },
      { k: "particleDensity", label: "Mật độ hạt", t: "num", min: 0, max: 1, step: 0.05 },
      { k: "lightning", label: "Sấm sét (khi bão)", t: "bool" },
    ],
  },
  {
    name: "Thiên nhiên",
    ctl: [
      { k: "grassAnim", label: "Cỏ chuyển động", t: "bool" },
      { k: "leafAnim", label: "Lá cây đung đưa", t: "bool" },
      { k: "windStrength", label: "Sức gió", t: "num", min: 0, max: 2, step: 0.05 },
      { k: "fireflies", label: "Đom đóm", t: "bool" },
      { k: "torches", label: "Đuốc", t: "bool" },
      { k: "torchFlicker", label: "Độ chập chờn đuốc", t: "num", min: 0, max: 1, step: 0.05 },
    ],
  },
  {
    name: "Hậu kỳ",
    ctl: [
      { k: "pathTracing", label: "Path tracing thật", t: "bool" },
      {
        k: "ptMode",
        label: "Cách dựng hình",
        t: "select",
        opts: ["ray", "path"],
        labels: { ray: "Ray tracing", path: "Path tracing" },
      },
      { k: "ptResolutionScale", label: "Độ phân giải PT", t: "num", min: 0.5, max: 1, step: 0.05 },
      { k: "ptMaxSamples", label: "Số mẫu tối đa", t: "num", min: 32, max: 1024, step: 32 },
      { k: "ptMaxBounces", label: "Số lần nảy tối đa", t: "num", min: 1, max: 8, step: 1 },
      { k: "ptDenoiser", label: "Bộ khử nhiễu", t: "bool" },
      { k: "bloom", label: "Bloom", t: "bool" },
      { k: "bloomIntensity", label: "Cường độ bloom", t: "num", min: 0, max: 4, step: 0.05 },
      { k: "ao", label: "Ambient Occlusion", t: "bool" },
      { k: "aoIntensity", label: "Cường độ AO", t: "num", min: 0, max: 6, step: 0.1 },
      { k: "godrays", label: "God Rays", t: "bool" },
      { k: "dof", label: "Depth of Field", t: "bool" },
      { k: "dofFocus", label: "Tiêu cự", t: "num", min: 0, max: 0.1, step: 0.001 },
      { k: "chroma", label: "Chromatic Aberration", t: "bool" },
      { k: "chromaAmount", label: "Độ lệch màu", t: "num", min: 0, max: 0.01, step: 0.0005 },
      { k: "vignette", label: "Vignette", t: "bool" },
      { k: "vignetteAmount", label: "Độ tối viền", t: "num", min: 0, max: 1, step: 0.05 },
      { k: "grain", label: "Film Grain", t: "bool" },
      { k: "grainAmount", label: "Độ hạt", t: "num", min: 0, max: 0.6, step: 0.01 },
      { k: "tonemap", label: "Filmic Tonemapping", t: "bool" },
      { k: "contrast", label: "Tương phản", t: "num", min: -0.5, max: 0.5, step: 0.01 },
      { k: "saturation", label: "Bão hòa màu", t: "num", min: -1, max: 1, step: 0.01 },
      { k: "hue", label: "Sắc độ", t: "num", min: -3.14, max: 3.14, step: 0.01 },
      { k: "dpr", label: "Độ phân giải render", t: "num", min: 0.5, max: 2, step: 0.25 },
    ],
  },
];
