import { useEffect, useMemo, useRef, useState } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { OrbitControls, Sky, Stars } from "@react-three/drei";
import { EffectComposer, Bloom, N8AO, DepthOfField, GodRays, ChromaticAberration, Vignette, Noise, ToneMapping, HueSaturation, BrightnessContrast } from "@react-three/postprocessing";
import { BlendFunction, ToneMappingMode } from "postprocessing";
import * as THREE from "three";
import { useGame } from "./settings";

const SIZE = 72, WATER = 4.5;
export const height = (x: number, z: number) =>
  Math.floor(6 + 4 * Math.sin(x * 0.15) * Math.cos(z * 0.12) + 3 * Math.sin(x * 0.05 + z * 0.07) + 2 * Math.cos(z * 0.2 + x * 0.03));
const hash = (x: number, z: number) => { const s = Math.sin(x * 127.1 + z * 311.7) * 43758.5453; return s - Math.floor(s); };

function noiseTex() {
  const c = document.createElement("canvas"); c.width = c.height = 16; const g = c.getContext("2d")!;
  for (let i = 0; i < 16; i++) for (let j = 0; j < 16; j++) { const v = 200 + Math.random() * 55; g.fillStyle = `rgb(${v},${v},${v})`; g.fillRect(i, j, 1, 1); }
  const t = new THREE.CanvasTexture(c); t.magFilter = THREE.NearestFilter; t.minFilter = THREE.NearestFilter; t.colorSpace = THREE.SRGBColorSpace; return t;
}

function sway(mat: THREE.MeshLambertMaterial, u: { uTime: { value: number }; uWind: { value: number } }) {
  mat.onBeforeCompile = (s) => {
    s.uniforms["uTime"] = u.uTime; s.uniforms["uWind"] = u.uWind;
    s.vertexShader = "uniform float uTime; uniform float uWind;\n" + s.vertexShader.replace("#include <begin_vertex>", `#include <begin_vertex>
      vec4 swp = instanceMatrix * vec4(position, 1.0);
      float k = max(position.y + 0.5, 0.0);
      transformed.x += sin(uTime * 2.3 + swp.x * 0.6 + swp.z * 0.3) * uWind * 0.18 * k;
      transformed.z += cos(uTime * 1.7 + swp.z * 0.5) * uWind * 0.12 * k;`);
  };
  return mat;
}

const U = {
  grass: { uTime: { value: 0 }, uWind: { value: 0 } },
  leaf: { uTime: { value: 0 }, uWind: { value: 0 } },
};

function Terrain() {
  const { blocks, trunks, leaves, grass } = useMemo(() => {
    const blocks: [number, number, number, THREE.Color][] = [], trunks: number[][] = [], leaves: number[][] = [], grass: number[][] = [];
    for (let x = 0; x < SIZE; x++) for (let z = 0; z < SIZE; z++) {
      const wx = x - SIZE / 2, wz = z - SIZE / 2, h = height(wx, wz);
      const low = Math.min(h, height(wx + 1, wz), height(wx - 1, wz), height(wx, wz + 1), height(wx, wz - 1)) - 1;
      for (let y = Math.max(low, h - 4); y <= h; y++) {
        let c: string;
        if (y === h) c = h <= WATER + 0.5 ? "#d8c58a" : h > 12 ? "#f2f4f7" : h > 10 ? "#8a8a8a" : "#5fa83b";
        else c = y > h - 2 && h > WATER + 0.5 && h <= 10 ? "#7a5534" : "#7c7c7c";
        blocks.push([wx, y, wz, new THREE.Color(c)]);
      }
      const r = hash(wx, wz);
      if (h > WATER + 1 && h < 10) {
        if (r < 0.025 && Math.abs(wx) < 33 && Math.abs(wz) < 33) {
          for (let t = 1; t <= 4; t++) trunks.push([wx, h + t, wz]);
          for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let c2 = 0; c2 < 2; c2++) leaves.push([wx + a, h + 4 + c2, wz + b]);
          leaves.push([wx, h + 6, wz]);
        } else if (r > 0.55) grass.push([wx + (hash(wz, wx) - 0.5) * 0.6, h + 0.85, wz, r * 6.28]);
      }
    }
    return { blocks, trunks, leaves, grass };
  }, []);
  const tex = useMemo(noiseTex, []);
  const boxGeo = useMemo(() => new THREE.BoxGeometry(), []);
  const ref = useRef<THREE.InstancedMesh>(null);
  const tRef = useRef<THREE.InstancedMesh>(null), lRef = useRef<THREE.InstancedMesh>(null), gRef = useRef<THREE.InstancedMesh>(null);
  const leafMat = useMemo(() => sway(new THREE.MeshLambertMaterial({ color: "#3f8a2c", map: tex }), U.leaf), [tex]);
  const grassMat = useMemo(() => sway(new THREE.MeshLambertMaterial({ color: "#6cbf3f" }), U.grass), []);
  useEffect(() => {
    const m = new THREE.Matrix4();
    blocks.forEach(([x, y, z, c], i) => { m.makeTranslation(x, y, z); ref.current!.setMatrixAt(i, m); ref.current!.setColorAt(i, c); });
    ref.current!.instanceMatrix.needsUpdate = true; if (ref.current!.instanceColor) ref.current!.instanceColor.needsUpdate = true;
    trunks.forEach(([x, y, z], i) => { m.makeTranslation(x!, y!, z!); tRef.current!.setMatrixAt(i, m); }); tRef.current!.instanceMatrix.needsUpdate = true;
    leaves.forEach(([x, y, z], i) => { m.makeTranslation(x!, y!, z!); lRef.current!.setMatrixAt(i, m); }); lRef.current!.instanceMatrix.needsUpdate = true;
    const q = new THREE.Quaternion(), s = new THREE.Vector3(0.7, 0.7, 0.7);
    grass.forEach(([x, y, z, r], i) => { q.setFromAxisAngle(new THREE.Vector3(0, 1, 0), r!); m.compose(new THREE.Vector3(x, y, z), q, s); gRef.current!.setMatrixAt(i, m); });
    gRef.current!.instanceMatrix.needsUpdate = true;
  }, [blocks, trunks, leaves, grass]);
  const crossGeo = useMemo(() => {
    const a = new THREE.PlaneGeometry(1, 1), b = new THREE.PlaneGeometry(1, 1); b.rotateY(Math.PI / 2);
    const g = new THREE.BufferGeometry(); const pos = [...a.attributes["position"]!.array, ...b.attributes["position"]!.array];
    const nor = [...a.attributes["normal"]!.array, ...b.attributes["normal"]!.array].map((_, i) => (i % 3 === 1 ? 1 : 0));
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3));
    g.setIndex([0, 2, 1, 2, 3, 1, 4, 6, 5, 6, 7, 5, 0, 1, 2, 2, 1, 3, 4, 5, 6, 6, 5, 7]); return g;
  }, []);
  return (
    <group>
      <instancedMesh ref={ref} args={[undefined, undefined, blocks.length]} frustumCulled={false} castShadow receiveShadow>
        <boxGeometry /><meshLambertMaterial map={tex} />
      </instancedMesh>
      <instancedMesh ref={tRef} args={[undefined, undefined, trunks.length]} frustumCulled={false} castShadow receiveShadow>
        <boxGeometry /><meshLambertMaterial color="#5b3d22" map={tex} />
      </instancedMesh>
      <instancedMesh ref={lRef} args={[boxGeo, leafMat, leaves.length]} frustumCulled={false} castShadow receiveShadow />
      <instancedMesh ref={gRef} args={[crossGeo, grassMat, grass.length]} frustumCulled={false} receiveShadow />
    </group>
  );
}

const waterVert = `uniform float uTime, uWave, uWind; varying vec3 vW; varying vec3 vN;
void main(){ vec4 w = modelMatrix * vec4(position,1.0); float a = uWave * (0.5 + uWind);
 float f1 = w.x*0.4 + uTime*1.2, f2 = w.z*0.55 + uTime*0.9, f3 = (w.x+w.z)*0.9 + uTime*2.0;
 w.y += a*(0.25*sin(f1) + 0.2*sin(f2) + 0.08*sin(f3));
 float dx = a*(0.1*cos(f1) + 0.072*cos(f3)), dz = a*(0.11*cos(f2) + 0.072*cos(f3));
 vW = w.xyz; vN = normalize(vec3(-dx, 1.0, -dz)); gl_Position = projectionMatrix * viewMatrix * w; }`;
const waterFrag = `uniform vec3 uColor, uSky, uSunDir, uSunColor; uniform float uOpacity, uRefl, uTime, uRain; varying vec3 vW; varying vec3 vN;
void main(){ vec3 n = vN;
 if (uRain > 0.0) { vec2 cell = floor(vW.xz*0.6); vec2 c = fract(vW.xz*0.6) - 0.5; float ph = fract(uTime*0.8 + fract(sin(dot(cell, vec2(12.9,78.2)))*437.5));
  float r = length(c); float ring = sin((r - ph*0.5)*60.0) * smoothstep(0.5, 0.0, abs(r - ph*0.5)*6.0) * (1.0 - ph); n = normalize(n + vec3(c.x,0.0,c.y)*ring*uRain); }
 vec3 V = normalize(cameraPosition - vW); float fr = clamp(pow(1.0 - max(dot(n,V),0.0), 3.0)*uRefl + 0.03, 0.0, 1.0);
 vec3 H = normalize(uSunDir + V); float sp = pow(max(dot(n,H),0.0), 300.0) * uRefl * 4.0 * step(0.0, uSunDir.y);
 vec3 col = mix(uColor*(0.35 + 0.65*max(uSunDir.y,0.1)), uSky, fr) + uSunColor*sp;
 gl_FragColor = vec4(col, mix(uOpacity, 1.0, fr)); }`;

const cloudFrag = `uniform float uTime, uDensity, uBright, uSpeed; uniform vec3 uSunCol, uShade; varying vec2 vUv;
float h(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7)))*43758.5453); }
float n(vec2 p){ vec2 i=floor(p), f=fract(p); f=f*f*(3.0-2.0*f); return mix(mix(h(i),h(i+vec2(1,0)),f.x), mix(h(i+vec2(0,1)),h(i+1.0),f.x), f.y); }
float fbm(vec2 p){ float v=0.0, a=0.5; for(int i=0;i<5;i++){ v+=a*n(p); p*=2.03; a*=0.5; } return v; }
void main(){ vec2 p = vUv*12.0 + vec2(uTime*0.02*uSpeed, uTime*0.008*uSpeed);
 float d = fbm(p); float cov = smoothstep(1.0 - uDensity, 1.0 - uDensity + 0.35, d);
 float shade = fbm(p + 0.15); vec3 col = mix(uSunCol, uShade, clamp((shade - d)*4.0 + 0.4, 0.0, 1.0)) * uBright;
 float edge = smoothstep(0.5, 0.35, length(vUv - 0.5)); gl_FragColor = vec4(col, cov*edge*0.95); }`;

const partVert = `uniform float uTime, uSpeed, uSize, uSnow; attribute float aR; varying float vA;
void main(){ vec3 p = position; p.y = mod(p.y - uTime*uSpeed*(0.8 + aR*0.4), 50.0) - 5.0;
 if (uSnow > 0.5) { p.x += sin(uTime + aR*20.0)*0.8; p.z += cos(uTime*0.7 + aR*10.0)*0.8; }
 vec4 mv = modelViewMatrix * vec4(p,1.0); gl_PointSize = uSize * (60.0 / -mv.z); vA = 1.0; gl_Position = projectionMatrix * mv; }`;
const partFrag = `uniform vec3 uColor; uniform float uSnow; void main(){ vec2 c = gl_PointCoord - 0.5;
 float a = uSnow > 0.5 ? smoothstep(0.5, 0.2, length(c)) : smoothstep(0.08, 0.0, abs(c.x)) ; gl_FragColor = vec4(uColor, a*0.7); }`;

const flyVert = `uniform float uTime; attribute float aR; varying float vB;
void main(){ vec3 p = position + vec3(sin(uTime*0.6+aR*30.0), sin(uTime*1.3+aR*17.0)*0.5, cos(uTime*0.5+aR*23.0))*1.5;
 vec4 mv = modelViewMatrix * vec4(p,1.0); vB = 0.5 + 0.5*sin(uTime*3.0 + aR*50.0); gl_PointSize = 6.0*(30.0/-mv.z); gl_Position = projectionMatrix*mv; }`;
const flyFrag = `uniform float uVis; varying float vB; void main(){ float a = smoothstep(0.5,0.0,length(gl_PointCoord-0.5)); gl_FragColor = vec4(vec3(1.6,1.4,0.4)*vB, a*vB*uVis); }`;

const TORCHES: [number, number][] = [[-4, 3], [6, -5], [-10, -8], [12, 9], [2, 14]];

function skyColor(e: number, weather: string) {
  const night = new THREE.Color(0.02, 0.03, 0.07), dusk = new THREE.Color(0.95, 0.5, 0.3), day = new THREE.Color(0.55, 0.72, 0.95);
  const c = dusk.clone().lerp(day, THREE.MathUtils.smoothstep(e, 0, 0.4));
  const out = night.clone().lerp(c, THREE.MathUtils.smoothstep(e, -0.15, 0.05));
  if (weather !== "clear") out.lerp(new THREE.Color(0.45, 0.48, 0.52).multiplyScalar(Math.max(e, 0.1) + 0.2), weather === "storm" ? 0.8 : 0.55);
  return out;
}

export function World() {
  const s = useGame();
  const { scene, setDpr } = useThree();
  useEffect(() => setDpr(s.dpr), [s.dpr, setDpr]);
  const sun = useRef<THREE.DirectionalLight>(null), hemi = useRef<THREE.HemisphereLight>(null), flashL = useRef<THREE.PointLight>(null);
  const [sunMesh, setSunMesh] = useState<THREE.Mesh | null>(null);
  const torchLights = useRef<(THREE.PointLight | null)[]>([]);
  const flash = useRef(0); const clock = useRef(0);

  const sunDir = useMemo(() => {
    const a = ((s.time - 6) / 24) * Math.PI * 2;
    return new THREE.Vector3(Math.cos(a), Math.sin(a), 0.35).normalize();
  }, [s.time]);
  const sky = useMemo(() => skyColor(sunDir.y, s.weather), [sunDir.y, s.weather]);
  const dim = s.weather === "storm" ? 0.2 : s.weather === "clear" ? 1 : 0.45;

  const waterU = useMemo(() => ({ uTime: { value: 0 }, uWave: { value: 1 }, uWind: { value: 0.5 }, uColor: { value: new THREE.Color() }, uSky: { value: new THREE.Color() }, uSunDir: { value: new THREE.Vector3() }, uSunColor: { value: new THREE.Color(1, 0.9, 0.7) }, uOpacity: { value: 0.75 }, uRefl: { value: 1 }, uRain: { value: 0 } }), []);
  const cloudU = useMemo(() => ({ uTime: { value: 0 }, uDensity: { value: 0.5 }, uBright: { value: 1 }, uSpeed: { value: 1 }, uSunCol: { value: new THREE.Color() }, uShade: { value: new THREE.Color() } }), []);
  const partU = useMemo(() => ({ uTime: { value: 0 }, uSpeed: { value: 25 }, uSize: { value: 2 }, uSnow: { value: 0 }, uColor: { value: new THREE.Color() } }), []);
  const flyU = useMemo(() => ({ uTime: { value: 0 }, uVis: { value: 1 } }), []);

  const partCount = Math.floor(8000 * s.particleDensity);
  const partGeo = useMemo(() => {
    const g = new THREE.BufferGeometry(), p = new Float32Array(partCount * 3), r = new Float32Array(partCount);
    for (let i = 0; i < partCount; i++) { p[i * 3] = (Math.random() - 0.5) * 80; p[i * 3 + 1] = Math.random() * 50; p[i * 3 + 2] = (Math.random() - 0.5) * 80; r[i] = Math.random(); }
    g.setAttribute("position", new THREE.BufferAttribute(p, 3)); g.setAttribute("aR", new THREE.BufferAttribute(r, 1)); return g;
  }, [partCount]);
  const flyGeo = useMemo(() => {
    const n = Math.max(10, Math.floor(150 * s.particleDensity)), g = new THREE.BufferGeometry(), p = new Float32Array(n * 3), r = new Float32Array(n);
    for (let i = 0; i < n; i++) { const x = (Math.random() - 0.5) * 50, z = (Math.random() - 0.5) * 50; p[i * 3] = x; p[i * 3 + 1] = Math.max(height(Math.round(x), Math.round(z)), WATER) + 1.5 + Math.random() * 2; p[i * 3 + 2] = z; r[i] = Math.random(); }
    g.setAttribute("position", new THREE.BufferAttribute(p, 3)); g.setAttribute("aR", new THREE.BufferAttribute(r, 1)); return g;
  }, [s.particleDensity]);

  useEffect(() => {
    const l = sun.current; if (!l) return;
    l.shadow.mapSize.set(s.shadowRes, s.shadowRes); l.shadow.map?.dispose(); (l.shadow as { map: unknown }).map = null;
    const c = l.shadow.camera; c.left = c.bottom = -s.shadowDistance; c.right = c.top = s.shadowDistance; c.updateProjectionMatrix();
  }, [s.shadowRes, s.shadowDistance]);

  useFrame((_, dRaw) => {
    const dt = Math.min(dRaw, 0.05); clock.current += dt; const t = clock.current; const g = useGame.getState();
    if (g.daySpeed > 0) g.set({ time: (g.time + dt * g.daySpeed) % 24 });
    const day = sunDir.y > 0; const lightDir = day ? sunDir : sunDir.clone().negate();
    if (sun.current) {
      sun.current.position.copy(lightDir).multiplyScalar(80); sun.current.target.position.set(0, 0, 0); sun.current.target.updateMatrixWorld();
      const sunCol = new THREE.Color(1, 0.6 + 0.4 * Math.min(sunDir.y * 3, 1), 0.4 + 0.55 * Math.min(sunDir.y * 3, 1));
      sun.current.color.copy(day ? sunCol : new THREE.Color(0.6, 0.7, 1));
      sun.current.intensity = (day ? g.sunIntensity * Math.min(sunDir.y * 4, 1) : g.moonIntensity * Math.min(-sunDir.y * 4, 1)) * dim * g.exposure;
      sun.current.castShadow = g.shadows; sun.current.shadow.radius = g.shadowSoftness; sun.current.shadow.blurSamples = 8;
    }
    if (hemi.current) { hemi.current.intensity = g.ambient * (0.25 + 0.75 * THREE.MathUtils.smoothstep(sunDir.y, -0.2, 0.2)) * g.exposure + flash.current * 3; hemi.current.color.copy(sky); }
    if (g.weather === "storm" && g.lightning && Math.random() < dt * 0.35) flash.current = 1;
    flash.current *= Math.exp(-7 * dt); if (flashL.current) flashL.current.intensity = flash.current * 400;
    const nightF = 1 - THREE.MathUtils.smoothstep(sunDir.y, -0.1, 0.15);
    torchLights.current.forEach((l, i) => { if (l) l.intensity = (6 + 10 * nightF) * (1 - g.torchFlicker * 0.5 + g.torchFlicker * 0.5 * Math.sin(t * 13 + i * 7) * Math.sin(t * 7.3 + i)) * g.exposure; });
    U.grass.uTime.value = U.leaf.uTime.value = t;
    const wind = g.windStrength * (g.weather === "storm" ? 2 : 1);
    U.grass.uWind.value = g.grassAnim ? wind : 0; U.leaf.uWind.value = g.leafAnim ? wind * 0.4 : 0;
    waterU.uTime.value = t; waterU.uWave.value = g.waveIntensity * (g.weather === "storm" ? 1.8 : 1); waterU.uWind.value = wind;
    waterU.uColor.value.set(g.waterColor); waterU.uSky.value.copy(sky); waterU.uSunDir.value.copy(sunDir); waterU.uOpacity.value = g.waterOpacity; waterU.uRefl.value = g.reflection;
    waterU.uRain.value = g.rainRipples && (g.weather === "rain" || g.weather === "storm") ? 0.8 : 0;
    cloudU.uTime.value = t; cloudU.uSpeed.value = g.cloudSpeed * (1 + wind * 0.5); cloudU.uDensity.value = Math.min(1, g.cloudDensity + (g.weather === "clear" ? 0 : 0.35));
    cloudU.uBright.value = g.cloudBrightness * (0.15 + 0.85 * THREE.MathUtils.smoothstep(sunDir.y, -0.15, 0.2)) * (g.weather === "storm" ? 0.45 : 1) + flash.current;
    cloudU.uSunCol.value.set(1, 0.92 + 0.08 * Math.min(sunDir.y * 3, 1), 0.85 + 0.15 * Math.min(sunDir.y * 3, 1)); cloudU.uShade.value.copy(sky).multiplyScalar(0.7);
    partU.uTime.value = t; const snow = g.weather === "snow"; partU.uSnow.value = snow ? 1 : 0; partU.uSpeed.value = snow ? 2.5 : 28; partU.uSize.value = snow ? 3 : 4;
    partU.uColor.value.set(snow ? "#ffffff" : "#aec4dd");
    flyU.uTime.value = t; flyU.uVis.value = 0.1 + 0.9 * nightF;
    if (scene.fog instanceof THREE.FogExp2) { scene.fog.color.copy(sky); scene.fog.density = g.fogDensity * (g.weather === "clear" ? 1 : g.weather === "snow" ? 3 : 2); }
    scene.background = sky;
  });

  const precip = s.weather !== "clear" && partCount > 0;
  const showGod = s.godrays && sunMesh && sunDir.y > 0.02;
  return (
    <>
      <OrbitControls target={[0, 6, 0]} maxPolarAngle={Math.PI / 2.05} minDistance={8} maxDistance={90} enableDamping />
      {sunDir.y > -0.05 && <Sky sunPosition={sunDir.clone().multiplyScalar(100)} rayleigh={s.scattering * (s.weather === "clear" ? 1 : 0.3)} mieCoefficient={s.mie} mieDirectionalG={0.85} turbidity={s.weather === "clear" ? 2.5 : 12} distance={4000} />}
      {s.stars && <Stars radius={300} depth={60} count={4000} factor={5} fade speed={0.5} />}
      <mesh ref={setSunMesh} position={sunDir.clone().multiplyScalar(220)}>
        <sphereGeometry args={[8, 16, 16]} /><meshBasicMaterial color={[3, 2.6, 1.8]} transparent opacity={sunDir.y > 0 ? 1 : 0} fog={false} />
      </mesh>
      <mesh position={sunDir.clone().multiplyScalar(-220)}>
        <sphereGeometry args={[5, 16, 16]} /><meshBasicMaterial color={[1.4, 1.5, 1.8]} fog={false} />
      </mesh>
      {s.fog && <fogExp2 attach="fog" args={["#ffffff", s.fogDensity]} />}
      <hemisphereLight ref={hemi} groundColor="#3a3020" />
      <directionalLight ref={sun} castShadow shadow-bias={-0.0005} shadow-normalBias={0.05} shadow-camera-near={1} shadow-camera-far={200} />
      <pointLight ref={flashL} position={[10, 60, -10]} color="#cfd8ff" distance={0} decay={1} intensity={0} />
      <Terrain />
      {s.water && (
        <mesh position={[0, WATER + 0.3, 0]}>
          <planeGeometry args={[SIZE, SIZE, 120, 120]} onUpdate={(g) => { if (!g.userData["r"]) { g.rotateX(-Math.PI / 2); g.userData["r"] = 1; } }} />
          <shaderMaterial vertexShader={waterVert} fragmentShader={waterFrag} uniforms={waterU} transparent depthWrite={false} />
        </mesh>
      )}
      {s.clouds && (
        <mesh position={[0, s.cloudHeight, 0]} rotation-x={Math.PI / 2}>
          <planeGeometry args={[600, 600]} />
          <shaderMaterial vertexShader="varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.0); }" fragmentShader={cloudFrag} uniforms={cloudU} transparent depthWrite={false} side={THREE.DoubleSide} />
        </mesh>
      )}
      {precip && <points geometry={partGeo}><shaderMaterial vertexShader={partVert} fragmentShader={partFrag} uniforms={partU} transparent depthWrite={false} /></points>}
      {s.fireflies && <points geometry={flyGeo}><shaderMaterial vertexShader={flyVert} fragmentShader={flyFrag} uniforms={flyU} transparent depthWrite={false} blending={THREE.AdditiveBlending} /></points>}
      {s.torches && TORCHES.map(([x, z], i) => { const y = Math.max(height(x, z), WATER) + 1; return (
        <group key={i} position={[x, y, z]}>
          <mesh position={[0, 0.1, 0]} castShadow><boxGeometry args={[0.15, 0.8, 0.15]} /><meshLambertMaterial color="#6b4a2b" /></mesh>
          <mesh position={[0, 0.6, 0]}><boxGeometry args={[0.2, 0.2, 0.2]} /><meshBasicMaterial color={[4, 2, 0.6]} /></mesh>
          <pointLight ref={(l) => { torchLights.current[i] = l; }} position={[0, 0.9, 0]} color="#ffa040" distance={14} decay={1.6} />
        </group>); })}
      <EffectComposer autoClear={false} multisampling={0} enableNormalPass={s.ao}>
        <>{s.ao && <N8AO aoRadius={2} intensity={s.aoIntensity} distanceFalloff={1} />}</>
        <>{showGod && sunMesh && <GodRays sun={sunMesh} samples={40} density={0.96} decay={0.93} weight={0.4} exposure={0.5} blur />}</>
        <>{s.dof && <DepthOfField focusDistance={s.dofFocus} focalLength={0.03} bokehScale={4} />}</>
        <>{s.bloom && <Bloom intensity={s.bloomIntensity} luminanceThreshold={0.85} mipmapBlur />}</>
        <>{s.chroma && <ChromaticAberration offset={new THREE.Vector2(s.chromaAmount, s.chromaAmount)} radialModulation={false} modulationOffset={0} />}</>
        <HueSaturation hue={s.hue} saturation={s.saturation} />
        <BrightnessContrast contrast={s.contrast} />
        <ToneMapping mode={s.tonemap ? ToneMappingMode.ACES_FILMIC : ToneMappingMode.LINEAR} />
        <>{s.vignette && <Vignette darkness={s.vignetteAmount} offset={0.3} />}</>
        <>{s.grain && <Noise opacity={s.grainAmount} blendFunction={BlendFunction.OVERLAY} />}</>
      </EffectComposer>
    </>
  );
}
