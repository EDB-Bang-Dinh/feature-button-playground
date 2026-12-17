import { create } from "zustand";

export type Weather = "clear" | "rain" | "storm" | "snow";

// The three modes the on-screen selector offers. `weather`/`windStrength` are what
// the rasterised scene already reads (particles, water churn, grass and leaf sway);
// rain/wind are the raw factors the ray tracer blends every weather effect with, so
// a mode switch fades instead of snapping.
export type WeatherMode = "sunny" | "windy" | "rainy";

export const WEATHER_MODES: Record<
  WeatherMode,
  { label: string; rain: number; wind: number; weather: Weather; windStrength: number }
> = {
  sunny: { label: "Nắng", rain: 0, wind: 0, weather: "clear", windStrength: 0.6 },
  windy: { label: "Gió", rain: 0, wind: 1, weather: "clear", windStrength: 1.6 },
  rainy: { label: "Mưa", rain: 1, wind: 0.7, weather: "rain", windStrength: 1.2 },
};

export type Settings = {
  time: number;
  daySpeed: number;
  weatherMode: WeatherMode;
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
  ptResolutionScale: number;
  ptMaxBounces: number;
  ptDenoiser: boolean;
};

export const DEFAULTS: Settings = {
  time: 17,
  daySpeed: 0.1,
  weatherMode: "sunny",
  sunIntensity: 0.85,
  moonIntensity: 0.35,
  ambient: 0.35,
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
  bloomIntensity: 0.25,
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
  ptResolutionScale: 1,
  ptMaxBounces: 2,
  ptDenoiser: false,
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

export type PathTracingStatus = "disabled" | "building" | "active" | "error";

// ?preset=Performance | ?pt=0 | ?dpr=1 | ?time=12 | ?speed=0 | ?weather=rainy — mở bản
// nhẹ, ghim khung giờ mà không cần chỉnh tay (`?speed=0` dừng vòng ngày/đêm), hoặc
// chọn sẵn chế độ thời tiết (`sunny` / `windy` / `rainy`).
function querySettings(): Partial<Settings> {
  if (typeof window === "undefined") return {};
  const params = new URLSearchParams(window.location.search);
  const out: Partial<Settings> = {};
  const presetName = params.get("preset");
  if (presetName && PRESETS[presetName]) Object.assign(out, PRESETS[presetName]);
  const pt = params.get("pt");
  if (pt === "0") out.pathTracing = false;
  if (pt === "1") out.pathTracing = true;
  const dpr = Number(params.get("dpr"));
  if (params.has("dpr") && Number.isFinite(dpr) && dpr > 0) out.dpr = dpr;
  const time = Number(params.get("time"));
  if (params.has("time") && Number.isFinite(time) && time >= 0 && time <= 24) out.time = time;
  const speed = Number(params.get("speed"));
  if (params.has("speed") && Number.isFinite(speed) && speed >= 0 && speed <= 2) {
    out.daySpeed = speed;
  }
  const weather = params.get("weather") as WeatherMode | null;
  if (weather && weather in WEATHER_MODES) {
    out.weatherMode = weather;
    out.weather = WEATHER_MODES[weather].weather;
    out.windStrength = WEATHER_MODES[weather].windStrength;
  }
  return out;
}

const INITIAL = querySettings();

type Store = Settings & {
  pathTracingStatus: PathTracingStatus;
  setPathTracingStatus: (status: PathTracingStatus) => void;
  set: (p: Partial<Settings>) => void;
  setWeatherMode: (mode: WeatherMode) => void;
  preset: (n: string) => void;
};

export const useGame = create<Store>((set) => ({
  ...DEFAULTS,
  ...INITIAL,
  pathTracingStatus: (INITIAL.pathTracing ?? DEFAULTS.pathTracing) ? "building" : "disabled",
  setPathTracingStatus: (pathTracingStatus) => set({ pathTracingStatus }),
  set: (p) => set(p),
  setWeatherMode: (weatherMode) => {
    const mode = WEATHER_MODES[weatherMode];
    set({ weatherMode, weather: mode.weather, windStrength: mode.windStrength });
  },
  preset: (n) => {
    const next = { ...DEFAULTS, ...PRESETS[n] };
    set({ ...next, pathTracingStatus: next.pathTracing ? "building" : "disabled" });
  },
}));

