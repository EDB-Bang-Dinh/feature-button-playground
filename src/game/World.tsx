import { memo, useEffect, useMemo, useRef, useState } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { MeshReflectorMaterial, Sky, Stars } from "@react-three/drei";
import {
  EffectComposer,
  Bloom,
  N8AO,
  DepthOfField,
  GodRays,
  ChromaticAberration,
  Vignette,
  Noise,
  ToneMapping,
  HueSaturation,
  BrightnessContrast,
} from "@react-three/postprocessing";
import { BlendFunction, ToneMappingMode } from "postprocessing";
import * as THREE from "three";
import { PathTracer } from "./path-tracer/PathTracer";
import { useGame } from "./settings";
import { buildChunkMesh, type ChunkMesh } from "./voxel-mesher";
import {
  CHUNK,
  TORCH_COUNT,
  WATER,
  WINDOW,
  chunkIndex,
  getChunk,
  height,
  isTreeColumn,
  nearestTorches,
  skyColor,
  sunDirection,
} from "./terrain";

export { height } from "./terrain";

// Written by FirstPersonMovement every frame. The systems that stream geometry
// around the player read it instead of going through React state, so walking
// costs nothing until a chunk boundary is crossed.
const playerPosition = new THREE.Vector3(10, 9.5, -10);

// Chunks of terrain kept alive around the player. WINDOW is the side of the
// voxel box the tracer marches, so this radius covers the same ground.
const CHUNK_RADIUS = Math.ceil(WINDOW / 2 / CHUNK);
// The water plane is centred on the player and reaches a little past the chunk
// ring, so its edge reads as the horizon. It stays close to the old world scale
// because the wave grid is a fixed number of segments: a much larger plane would
// stretch the same vertices into flat ramps.
const WATER_SPAN = WINDOW + CHUNK * 2;

function noiseTex() {
  const c = document.createElement("canvas");
  c.width = c.height = 16;
  const g = c.getContext("2d")!;
  for (let i = 0; i < 16; i++)
    for (let j = 0; j < 16; j++) {
      const v = 200 + Math.random() * 55;
      g.fillStyle = `rgb(${v},${v},${v})`;
      g.fillRect(i, j, 1, 1);
    }
  const t = new THREE.CanvasTexture(c);
  t.magFilter = THREE.NearestFilter;
  t.minFilter = THREE.NearestFilter;
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

type WaterDataMap = { texture: THREE.DataTexture; data: Uint8Array; size: number };
type WaterMaps = { normal: WaterDataMap; distortion: WaterDataMap };

function createWaterDataMap(size: number): WaterDataMap {
  const data = new Uint8Array(size * size * 4);
  const texture = new THREE.DataTexture(data, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.magFilter = THREE.LinearFilter;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.generateMipmaps = true;
  texture.colorSpace = THREE.NoColorSpace;
  return { texture, data, size };
}

function updateWaterMaps(maps: WaterMaps, time: number, windStrength: number) {
  const speed = 1 + windStrength * 0.45;
  const tau = Math.PI * 2;
  for (let y = 0; y < maps.normal.size; y++) {
    const v = (y / maps.normal.size) * tau;
    for (let x = 0; x < maps.normal.size; x++) {
      const u = (x / maps.normal.size) * tau;
      const a = 3 * u + 2 * v + time * speed;
      const b = -2 * u + 5 * v - time * speed * 1.25;
      const c = 7 * u + 6 * v + time * speed * 1.65;
      const slopeX = 0.032 * Math.cos(a) * 3 - 0.014 * Math.cos(b) * 2 + 0.006 * Math.cos(c) * 7;
      const slopeY = 0.032 * Math.cos(a) * 2 + 0.014 * Math.cos(b) * 5 + 0.006 * Math.cos(c) * 6;
      const inverseLength = 1 / Math.hypot(slopeX, slopeY, 1);
      const index = (y * maps.normal.size + x) * 4;
      maps.normal.data[index] = Math.round((0.5 - slopeX * inverseLength * 0.5) * 255);
      maps.normal.data[index + 1] = Math.round((0.5 - slopeY * inverseLength * 0.5) * 255);
      maps.normal.data[index + 2] = Math.round((0.5 + inverseLength * 0.5) * 255);
      maps.normal.data[index + 3] = 255;

      const distortion = 0.5 + 0.25 * Math.sin(a) + 0.17 * Math.sin(b) + 0.08 * Math.sin(c);
      const distortionIndex = (y * maps.distortion.size + x) * 4;
      const channel = Math.round(THREE.MathUtils.clamp(distortion, 0, 1) * 255);
      maps.distortion.data[distortionIndex] = channel;
      maps.distortion.data[distortionIndex + 1] = channel;
      maps.distortion.data[distortionIndex + 2] = channel;
      maps.distortion.data[distortionIndex + 3] = 255;
    }
  }
  maps.normal.texture.needsUpdate = true;
  maps.distortion.texture.needsUpdate = true;
}

function createWaterMaps(): WaterMaps {
  const maps = { normal: createWaterDataMap(96), distortion: createWaterDataMap(96) };
  maps.normal.texture.repeat.set(4, 4);
  updateWaterMaps(maps, 0, 0);
  return maps;
}

function sway(
  mat: THREE.MeshStandardMaterial,
  u: { uTime: { value: number }; uWind: { value: number } },
) {
  mat.onBeforeCompile = (s) => {
    s.uniforms["uTime"] = u.uTime;
    s.uniforms["uWind"] = u.uWind;
    s.vertexShader =
      "uniform float uTime; uniform float uWind;\n" +
      s.vertexShader.replace(
        "#include <begin_vertex>",
        `#include <begin_vertex>
      vec4 swp = instanceMatrix * vec4(position, 1.0);
      float k = max(position.y + 0.5, 0.0);
      transformed.x += sin(uTime * 2.3 + swp.x * 0.6 + swp.z * 0.3) * uWind * 0.18 * k;
      transformed.z += cos(uTime * 1.7 + swp.z * 0.5) * uWind * 0.12 * k;`,
      );
  };
  return mat;
}

const U = {
  grass: { uTime: { value: 0 }, uWind: { value: 0 } },
  leaf: { uTime: { value: 0 }, uWind: { value: 0 } },
};

const Terrain = memo(function Terrain({ pathTracing }: { pathTracing: boolean }) {
  const [center, setCenter] = useState(() => ({
    cx: chunkIndex(playerPosition.x),
    cz: chunkIndex(playerPosition.z),
  }));
  const meshes = useRef(new Map<string, ChunkMesh>());
  // Bumped whenever the streamed mesh list changes; the list itself lives in a ref
  // so building a chunk costs a re-render rather than a state snapshot.
  const [, setRevision] = useState(0);
  const tex = useMemo(noiseTex, []);
  const boxGeo = useMemo(() => new THREE.BoxGeometry(), []);
  const tRef = useRef<THREE.InstancedMesh>(null),
    lRef = useRef<THREE.InstancedMesh>(null),
    gRef = useRef<THREE.InstancedMesh>(null);
  const leafMat = useMemo(() => {
    const material = new THREE.MeshStandardMaterial({
      color: "#3f8a2c",
      map: tex,
      roughness: 0.92,
    });
    return pathTracing ? material : sway(material, U.leaf);
  }, [tex, pathTracing]);
  const grassMat = useMemo(() => {
    const material = new THREE.MeshStandardMaterial({
      color: "#6cbf3f",
      roughness: 0.95,
      side: THREE.DoubleSide,
    });
    return pathTracing ? material : sway(material, U.grass);
  }, [pathTracing]);

  // Chunks are built a few per frame, nearest first: a full ring would take
  // hundreds of milliseconds and would stall the frame it was built in.
  useFrame(() => {
    if (pathTracing) return;
    const cx = chunkIndex(playerPosition.x),
      cz = chunkIndex(playerPosition.z);
    if (cx !== center.cx || cz !== center.cz) {
      setCenter({ cx, cz });
      return;
    }
    const ring: { key: string; d2: number }[] = [];
    for (let dz = -CHUNK_RADIUS; dz <= CHUNK_RADIUS; dz++)
      for (let dx = -CHUNK_RADIUS; dx <= CHUNK_RADIUS; dx++)
        ring.push({ key: `${cx + dx}:${cz + dz}`, d2: dx * dx + dz * dz });
    ring.sort((a, b) => a.d2 - b.d2);
    const wanted = new Set(ring.map((r) => r.key));
    let changed = false;
    for (const [key, mesh] of meshes.current)
      if (!wanted.has(key)) {
        mesh.geometry.dispose();
        meshes.current.delete(key);
        changed = true;
      }
    let budget = 3;
    for (const { key } of ring) {
      if (budget <= 0) break;
      if (meshes.current.has(key)) continue;
      const [kx, kz] = key.split(":");
      meshes.current.set(key, buildChunkMesh(Number(kx), Number(kz)));
      budget--;
      changed = true;
    }
    if (changed) setRevision((r) => r + 1);
  });

  useEffect(
    () => () => {
      meshes.current.forEach(({ geometry }) => geometry.dispose());
      meshes.current.clear();
    },
    [],
  );

  const content = useMemo(() => {
    const trunks: number[][] = [],
      leaves: number[][] = [],
      grass: number[][] = [];
    for (let dz = -CHUNK_RADIUS; dz <= CHUNK_RADIUS; dz++)
      for (let dx = -CHUNK_RADIUS; dx <= CHUNK_RADIUS; dx++) {
        const chunk = getChunk(center.cx + dx, center.cz + dz);
        trunks.push(...chunk.trunks);
        leaves.push(...chunk.leaves);
        grass.push(...chunk.grass);
      }
    return { trunks, leaves, grass };
  }, [center]);
  const { trunks, leaves, grass } = content;

  useEffect(() => {
    const m = new THREE.Matrix4();
    trunks.forEach(([x, y, z], i) => {
      m.makeTranslation(x!, y!, z!);
      tRef.current!.setMatrixAt(i, m);
    });
    tRef.current!.instanceMatrix.needsUpdate = true;
    leaves.forEach(([x, y, z], i) => {
      m.makeTranslation(x!, y!, z!);
      lRef.current!.setMatrixAt(i, m);
    });
    lRef.current!.instanceMatrix.needsUpdate = true;
    const q = new THREE.Quaternion(),
      s = new THREE.Vector3(0.7, 0.7, 0.7);
    grass.forEach(([x, y, z, r], i) => {
      q.setFromAxisAngle(new THREE.Vector3(0, 1, 0), r!);
      m.compose(new THREE.Vector3(x, y, z), q, s);
      gRef.current!.setMatrixAt(i, m);
    });
    gRef.current!.instanceMatrix.needsUpdate = true;
  }, [trunks, leaves, grass]);
  const crossGeo = useMemo(() => {
    const a = new THREE.PlaneGeometry(1, 1),
      b = new THREE.PlaneGeometry(1, 1);
    b.rotateY(Math.PI / 2);
    const g = new THREE.BufferGeometry();
    const pos = [...a.attributes["position"]!.array, ...b.attributes["position"]!.array];
    const nor = [...a.attributes["normal"]!.array, ...b.attributes["normal"]!.array];
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3));
    g.setIndex([0, 2, 1, 2, 3, 1, 4, 6, 5, 6, 7, 5]);
    return g;
  }, []);
  const enableShadows = !pathTracing;
  // The instanced meshes size themselves from their count, which only changes when
  // the ring is re-centred. Streaming a chunk into an existing ring must not
  // remount them, because the matrices are written once per ring.
  const ringKey = `${center.cx}:${center.cz}`;
  return (
    <group>
      {Array.from(meshes.current.values()).map(({ key, geometry }) => (
        <mesh
          key={key}
          geometry={geometry}
          castShadow={enableShadows}
          receiveShadow={enableShadows}
        >
          <meshStandardMaterial map={tex} roughness={0.94} vertexColors />
        </mesh>
      ))}
      <instancedMesh
        key={`t${ringKey}`}
        ref={tRef}
        args={[undefined, undefined, trunks.length]}
        frustumCulled={false}
        castShadow={enableShadows}
        receiveShadow={enableShadows}
      >
        <boxGeometry />
        <meshStandardMaterial color="#5b3d22" map={tex} roughness={0.9} />
      </instancedMesh>
      <instancedMesh
        key={`l${ringKey}`}
        ref={lRef}
        args={[boxGeo, leafMat, leaves.length]}
        frustumCulled={false}
        castShadow={enableShadows}
        receiveShadow={enableShadows}
      />
      <instancedMesh
        key={`g${ringKey}`}
        ref={gRef}
        args={[crossGeo, grassMat, grass.length]}
        frustumCulled={false}
        receiveShadow={enableShadows}
      />
    </group>
  );
});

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

const FirstPersonMovement = memo(function FirstPersonMovement() {
  const { camera, gl } = useThree();
  const keys = useRef(new Set<string>());
  const velocityY = useRef(0);
  const grounded = useRef(false);
  const active = useRef(false);
  const dragging = useRef(false);
  const lastPointer = useRef({ x: 0, y: 0 });
  const forward = useMemo(() => new THREE.Vector3(), []);
  const right = useMemo(() => new THREE.Vector3(), []);
  const movement = useMemo(() => new THREE.Vector3(), []);

  useEffect(() => {
    camera.rotation.order = "YXZ";
    playerPosition.copy(camera.position);
  }, [camera]);

  useEffect(() => {
    const el = gl.domElement;
    const applyLook = (dx: number, dy: number) => {
      camera.rotation.order = "YXZ";
      camera.rotation.y -= dx * 0.0015;
      camera.rotation.x = THREE.MathUtils.clamp(camera.rotation.x - dy * 0.0015, -1.35, 1.35);
    };
    const onDown = (event: PointerEvent) => {
      if (event.button !== 0) return;
      active.current = true;
      dragging.current = true;
      lastPointer.current = { x: event.clientX, y: event.clientY };
      const el2 = document.activeElement;
      if (el2 instanceof HTMLElement) el2.blur();
      try {
        const request = el.requestPointerLock() as unknown as Promise<void> | undefined;
        request?.catch(() => {});
      } catch {
        /* trình duyệt chặn pointer lock: dùng kéo chuột để xoay */
      }
    };
    const onMove = (event: PointerEvent) => {
      const locked = document.pointerLockElement === el;
      if (!locked && !dragging.current) return;
      const rawDx = locked ? event.movementX : event.clientX - lastPointer.current.x;
      const rawDy = locked ? event.movementY : event.clientY - lastPointer.current.y;
      lastPointer.current = { x: event.clientX, y: event.clientY };

      const maxDelta = 50;
      const dx = Math.max(-maxDelta, Math.min(maxDelta, rawDx));
      const dy = Math.max(-maxDelta, Math.min(maxDelta, rawDy));

      applyLook(dx, dy);
    };
    const onUp = () => {
      dragging.current = false;
    };
    const onWindowDown = (event: PointerEvent) => {
      active.current = event.target === el;
    };
    const onLockChange = () => {
      if (document.pointerLockElement === el) active.current = true;
    };
    const onBlur = () => {
      dragging.current = false;
      active.current = false;
      keys.current.clear();
    };
    el.addEventListener("pointerdown", onDown);
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointerdown", onWindowDown);
    window.addEventListener("blur", onBlur);
    document.addEventListener("pointerlockchange", onLockChange);
    return () => {
      el.removeEventListener("pointerdown", onDown);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointerdown", onWindowDown);
      window.removeEventListener("blur", onBlur);
      document.removeEventListener("pointerlockchange", onLockChange);
    };
  }, [camera, gl]);

  useEffect(() => {
    const down = (event: KeyboardEvent) => {
      const target = event.target;
      if (target instanceof HTMLElement && ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName))
        return;
      if (["Space", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(event.code))
        event.preventDefault();
      keys.current.add(event.code);
    };
    const up = (event: KeyboardEvent) => keys.current.delete(event.code);
    const blur = () => keys.current.clear();
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    window.addEventListener("blur", blur);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
      window.removeEventListener("blur", blur);
    };
  }, []);

  const collidesWithTree = (x: number, z: number, feet: number) => {
    for (let tx = Math.floor(x) - 1; tx <= Math.floor(x) + 1; tx++) {
      for (let tz = Math.floor(z) - 1; tz <= Math.floor(z) + 1; tz++) {
        if (!isTreeColumn(tx, tz)) continue;
        const ground = height(tx, tz);
        const insideTree = Math.hypot(x - tx, z - tz) < 0.72;
        const overlapsTree = feet < ground + 6.5 && feet + 1.7 > ground;
        if (insideTree && overlapsTree) return true;
      }
    }
    return false;
  };

  useFrame((_, delta) => {
    if (!active.current && !document.pointerLockElement) return;
    const dt = Math.min(delta, 0.05);
    const activeKeys = keys.current;
    const turn = Number(activeKeys.has("ArrowLeft")) - Number(activeKeys.has("ArrowRight"));
    if (turn !== 0) {
      camera.rotation.order = "YXZ";
      camera.rotation.y += turn * dt * 1.9;
    }
    const forwardAmount =
      Number(activeKeys.has("KeyW") || activeKeys.has("ArrowUp")) -
      Number(activeKeys.has("KeyS") || activeKeys.has("ArrowDown"));
    const sideAmount = Number(activeKeys.has("KeyD")) - Number(activeKeys.has("KeyA"));
    camera.getWorldDirection(forward).setY(0).normalize();
    right.crossVectors(forward, camera.up).normalize();
    movement.copy(forward).multiplyScalar(forwardAmount).addScaledVector(right, sideAmount);
    const sprint = activeKeys.has("ShiftLeft") || activeKeys.has("ShiftRight") ? 1.9 : 1;
    if (movement.lengthSq() > 0) movement.normalize().multiplyScalar(dt * 5.5 * sprint);

    const feet = camera.position.y - 1.62;
    // No world edge any more: the terrain is generated around the player, so the
    // only bounds are the ones the geometry itself imposes.
    const x = camera.position.x + movement.x;
    const z = camera.position.z + movement.z;
    const nextGround = height(Math.round(x), Math.round(z)) + 0.5;
    const canStep = nextGround - feet <= 1.05;
    if (canStep && !collidesWithTree(x, camera.position.z, feet)) camera.position.x = x;
    if (canStep && !collidesWithTree(camera.position.x, z, feet)) camera.position.z = z;

    const floor = height(Math.round(camera.position.x), Math.round(camera.position.z)) + 0.5;
    if (grounded.current && activeKeys.has("Space")) {
      velocityY.current = 8;
      grounded.current = false;
    }
    velocityY.current -= 20 * dt;
    const nextFeet = feet + velocityY.current * dt;
    if (nextFeet <= floor) {
      camera.position.y = floor + 1.62;
      velocityY.current = 0;
      grounded.current = true;
    } else {
      camera.position.y = nextFeet + 1.62;
      grounded.current = false;
    }
    playerPosition.copy(camera.position);
  });

  return null;
});

export function World() {
  const s = useGame();
  const enableShadows = !s.pathTracing && s.shadows;
  const { scene, setDpr, camera } = useThree();
  useEffect(() => setDpr(s.dpr), [s.dpr, setDpr]);
  const sun = useRef<THREE.DirectionalLight>(null),
    hemi = useRef<THREE.HemisphereLight>(null),
    flashL = useRef<THREE.PointLight>(null);
  const [sunMesh, setSunMesh] = useState<THREE.Mesh | null>(null);
  const torchLights = useRef<(THREE.PointLight | null)[]>([]);
  const waterRef = useRef<THREE.Mesh>(null);
  // The sun, moon, stars and cloud walls travel with the player, so the fixed-size
  // sky rig reads as an infinitely large one.
  const skyRef = useRef<THREE.Group>(null);
  // Chunk the decorative systems (torches, fireflies, precipitation) are built for.
  // Only a chunk crossing re-renders them.
  const [home, setHome] = useState(() => ({
    cx: chunkIndex(playerPosition.x),
    cz: chunkIndex(playerPosition.z),
  }));
  const flash = useRef(0);
  const clock = useRef(0);
  const timeUpdate = useRef(0);

  const sunDir = useMemo(() => sunDirection(s.time), [s.time]);
  const sky = useMemo(() => skyColor(sunDir.y, s.weather), [sunDir.y, s.weather]);
  // While path tracing is on, the scene is only rendered during camera motion
  // (the tracer owns the frame otherwise). In that phase the scene has to look
  // like the path-traced image: sky gradient, clouds, fog and a reflective,
  // transparent water surface.
  const rasterLook = !s.pathTracing;
  const preview = s.pathTracing;
  const dim = s.weather === "storm" ? 0.2 : s.weather === "clear" ? 1 : 0.45;

  const cloudU = useMemo(
    () => ({
      uTime: { value: 0 },
      uDensity: { value: 0.5 },
      uBright: { value: 1 },
      uSpeed: { value: 1 },
      uSunCol: { value: new THREE.Color() },
      uShade: { value: new THREE.Color() },
    }),
    [],
  );
  const partU = useMemo(
    () => ({
      uTime: { value: 0 },
      uSpeed: { value: 25 },
      uSize: { value: 2 },
      uSnow: { value: 0 },
      uColor: { value: new THREE.Color() },
    }),
    [],
  );
  const flyU = useMemo(() => ({ uTime: { value: 0 }, uVis: { value: 1 } }), []);
  const waterMaps = useMemo(createWaterMaps, []);
  const waterNormalScale = useMemo(() => new THREE.Vector2(4, 4), []);
  const pathWaterNormalScale = useMemo(() => new THREE.Vector2(0.8, 0.8), []);
  const waterTextureTick = useRef(0);

  useEffect(
    () => () => {
      waterMaps.normal.texture.dispose();
      waterMaps.distortion.texture.dispose();
    },
    [waterMaps],
  );

  // Rain gets a denser column than snow or a storm's drizzle: the drop streaks need
  // overlap before the fall reads as weather instead of as scattered dots.
  const partCount =
    s.weather === "clear"
      ? 0
      : Math.floor((s.weather === "rain" ? 4200 : 2500) * s.particleDensity);
  const homeX = home.cx * CHUNK + CHUNK / 2;
  const homeZ = home.cz * CHUNK + CHUNK / 2;
  const partGeo = useMemo(() => {
    const g = new THREE.BufferGeometry(),
      p = new Float32Array(partCount * 3),
      r = new Float32Array(partCount);
    for (let i = 0; i < partCount; i++) {
      p[i * 3] = homeX + (Math.random() - 0.5) * 80;
      p[i * 3 + 1] = Math.random() * 50;
      p[i * 3 + 2] = homeZ + (Math.random() - 0.5) * 80;
      r[i] = Math.random();
    }
    g.setAttribute("position", new THREE.BufferAttribute(p, 3));
    g.setAttribute("aR", new THREE.BufferAttribute(r, 1));
    return g;
  }, [partCount, homeX, homeZ]);
  useEffect(() => () => partGeo.dispose(), [partGeo]);
  const flyGeo = useMemo(() => {
    const n = Math.max(10, Math.floor(150 * s.particleDensity)),
      g = new THREE.BufferGeometry(),
      p = new Float32Array(n * 3),
      r = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const x = homeX + (Math.random() - 0.5) * 50,
        z = homeZ + (Math.random() - 0.5) * 50;
      p[i * 3] = x;
      p[i * 3 + 1] =
        Math.max(height(Math.round(x), Math.round(z)), WATER) + 1.5 + Math.random() * 2;
      p[i * 3 + 2] = z;
      r[i] = Math.random();
    }
    g.setAttribute("position", new THREE.BufferAttribute(p, 3));
    g.setAttribute("aR", new THREE.BufferAttribute(r, 1));
    return g;
  }, [s.particleDensity, homeX, homeZ]);
  useEffect(() => () => flyGeo.dispose(), [flyGeo]);

  useEffect(() => {
    const l = sun.current;
    if (!l) return;
    l.shadow.mapSize.set(s.shadowRes, s.shadowRes);
    l.shadow.map?.dispose();
    (l.shadow as { map: unknown }).map = null;
    const c = l.shadow.camera;
    c.left = c.bottom = -s.shadowDistance;
    c.right = c.top = s.shadowDistance;
    c.updateProjectionMatrix();
  }, [s.shadowRes, s.shadowDistance]);

  useFrame((_, dRaw) => {
    const dt = Math.min(dRaw, 0.05);
    clock.current += dt;
    const t = clock.current;
    const g = useGame.getState();
    // While the tracer owns the frame the scene is not rendered at all, so the
    // animated parts of it can stay frozen. During the raster preview (camera
    // moving) the scene is drawn, so they have to keep moving.
    const rasterPhase = !g.pathTracing || g.pathTracingStatus !== "active";
    if (g.water && rasterPhase) {
      waterTextureTick.current += dt;
      if (waterTextureTick.current >= 1 / 24) {
        waterTextureTick.current %= 1 / 24;
        updateWaterMaps(waterMaps, t, g.windStrength);
      }
    }
    // The day clock runs in every mode: the ray tracer reads `sunDirection(s.time)`
    // from the store on each frame, so the sun rises and sets while it owns the
    // frame. Throttled to 20 Hz because `time` lives in the store and every write
    // re-renders the scene graph. The clock accumulates the raw frame delta, not the
    // movement `dt` (clamped to 50 ms for physics stability), otherwise a slow frame
    // silently steals sun time and the cycle stretches instead of tracking the wall
    // clock. 250 ms caps how far one stalled frame can jump the sun.
    if (g.daySpeed > 0) {
      timeUpdate.current += Math.min(dRaw, 0.25);
      if (timeUpdate.current >= 1 / 20) {
        g.set({ time: (g.time + timeUpdate.current * g.daySpeed) % 24 });
        timeUpdate.current = 0;
      }
    }
    if (waterRef.current) {
      // The plane travels with the player, snapped to a chunk so its vertices keep
      // landing on the same world coordinates. The waves are functions of world
      // position, so the surface does not swim when the plane moves.
      const waterX = chunkIndex(camera.position.x) * CHUNK;
      const waterZ = chunkIndex(camera.position.z) * CHUNK;
      waterRef.current.position.set(waterX, WATER + 0.08, waterZ);
      const geometry = waterRef.current.geometry;
      const position = geometry.attributes["position"] as THREE.BufferAttribute;
      let baseline = geometry.userData["baseline"] as Float32Array | undefined;
      if (!baseline) {
        baseline = Float32Array.from(position.array as ArrayLike<number>);
        geometry.userData["baseline"] = baseline;
      }
      if (rasterPhase) {
        const phase = t * (1.1 + g.windStrength * 0.5);
        for (let i = 0; i < position.count; i++) {
          const x = baseline[i * 3]! + waterX;
          const z = -baseline[i * 3 + 1]! + waterZ;
          const longWave = Math.sin((x + z * 0.28) * 0.3 + phase);
          const crossWave = Math.sin((z - x * 0.22) * 0.52 - phase * 1.2);
          const ripple = Math.sin((x - z) * 1.05 + phase * 1.7);
          const rawWave = g.waveIntensity * (0.34 * longWave + 0.18 * crossWave + 0.08 * ripple);
          const terrainHeight = height(Math.round(x), Math.round(z));
          const shorelineLimit = terrainHeight - (WATER + 0.08) - 0.02;
          const wave = terrainHeight > WATER + 0.5 ? Math.min(rawWave, shorelineLimit) : rawWave;
          position.setZ(i, baseline[i * 3 + 2]! + wave);
        }
        position.needsUpdate = true;
        geometry.computeVertexNormals();
      }
    }
    const day = sunDir.y > 0;
    const lightDir = day ? sunDir : sunDir.clone().negate();
    if (sun.current) {
      // The shadow frustum is a box around the light's target, so both have to sit
      // on the player; otherwise the lit area stays parked at the world origin.
      sun.current.position.copy(camera.position).addScaledVector(lightDir, g.shadowDistance + 40);
      sun.current.target.position.copy(camera.position);
      sun.current.target.updateMatrixWorld();
      const sunCol = new THREE.Color(
        1,
        0.6 + 0.4 * Math.min(sunDir.y * 3, 1),
        0.4 + 0.55 * Math.min(sunDir.y * 3, 1),
      );
      sun.current.color.copy(day ? sunCol : new THREE.Color(0.6, 0.7, 1));
      sun.current.intensity =
        (day
          ? g.sunIntensity * Math.min(sunDir.y * 4, 1)
          : g.moonIntensity * Math.min(-sunDir.y * 4, 1)) *
        dim *
        g.exposure;
      sun.current.castShadow = !g.pathTracing && g.shadows;
      sun.current.shadow.radius = g.shadowSoftness;
      sun.current.shadow.blurSamples = 8;
    }
    if (hemi.current) {
      hemi.current.intensity =
        g.ambient * (0.25 + 0.75 * THREE.MathUtils.smoothstep(sunDir.y, -0.2, 0.2)) * g.exposure +
        flash.current * 3;
      hemi.current.color.copy(sky);
    }
    if (rasterPhase && g.weather === "storm" && g.lightning && Math.random() < dt * 0.35)
      flash.current = 1;
    if (!rasterPhase) flash.current = 0;
    else flash.current *= Math.exp(-7 * dt);
    if (flashL.current) flashL.current.intensity = flash.current * 400;
    const nightF = 1 - THREE.MathUtils.smoothstep(sunDir.y, -0.1, 0.15);
    const torchFlicker = rasterPhase ? g.torchFlicker : 0;
    torchLights.current.forEach((l, i) => {
      if (l)
        l.intensity =
          (6 + 10 * nightF) *
          (1 -
            torchFlicker * 0.5 +
            torchFlicker * 0.5 * Math.sin(t * 13 + i * 7) * Math.sin(t * 7.3 + i)) *
          g.exposure;
    });
    U.grass.uTime.value = U.leaf.uTime.value = t;
    const wind = rasterPhase ? g.windStrength * (g.weather === "storm" ? 2 : 1) : 0;
    U.grass.uWind.value = g.grassAnim ? wind : 0;
    U.leaf.uWind.value = g.leafAnim ? wind * 0.4 : 0;
    cloudU.uTime.value = t;
    cloudU.uSpeed.value = g.cloudSpeed * (1 + wind * 0.5);
    cloudU.uDensity.value = Math.min(1, g.cloudDensity + (g.weather === "clear" ? 0 : 0.35));
    cloudU.uBright.value =
      g.cloudBrightness *
        (0.15 + 0.85 * THREE.MathUtils.smoothstep(sunDir.y, -0.15, 0.2)) *
        (g.weather === "storm" ? 0.45 : 1) +
      flash.current;
    const sunHeight = THREE.MathUtils.clamp(sunDir.y, 0, 1);
    cloudU.uSunCol.value.set(1, 0.68 + 0.3 * sunHeight, 0.42 + 0.48 * sunHeight);
    cloudU.uShade.value.copy(sky).multiplyScalar(0.7);
    partU.uTime.value = t;
    const snow = g.weather === "snow";
    partU.uSnow.value = snow ? 1 : 0;
    partU.uSpeed.value = snow ? 2.5 : 28;
    partU.uSize.value = snow ? 3 : 4;
    partU.uColor.value.set(snow ? "#ffffff" : "#aec4dd");
    flyU.uTime.value = t;
    flyU.uVis.value = 0.1 + 0.9 * nightF;
    skyRef.current?.position.set(camera.position.x, 0, camera.position.z);
    const homeCx = chunkIndex(camera.position.x),
      homeCz = chunkIndex(camera.position.z);
    if (homeCx !== home.cx || homeCz !== home.cz) setHome({ cx: homeCx, cz: homeCz });
    if (scene.fog instanceof THREE.FogExp2) {
      scene.fog.color.copy(sky);
      scene.fog.density = g.fogDensity * (g.weather === "clear" ? 1 : g.weather === "snow" ? 3 : 2);
    }
    scene.background = sky;
  });

  const precip = rasterLook && s.weather !== "clear" && partCount > 0;
  const showGod = s.godrays && sunMesh && sunDir.y > 0.02;
  // The visible torches are the ones nearest the player, capped at the number of
  // light slots the tracer gives a single frame, so the night lamps keep arriving
  // however far the player walks.
  const torchList = useMemo(() => nearestTorches(homeX, homeZ), [homeX, homeZ]);
  const cloudPlanes: { position: [number, number, number]; rotation: number }[] = [
    { position: [0, s.cloudHeight + 15, -105], rotation: 0 },
    { position: [105, s.cloudHeight + 15, 0], rotation: -Math.PI / 2 },
    { position: [0, s.cloudHeight + 15, 105], rotation: Math.PI },
    { position: [-105, s.cloudHeight + 15, 0], rotation: Math.PI / 2 },
  ];
  return (
    <>
      <FirstPersonMovement />
      <group ref={skyRef}>
        {rasterLook && sunDir.y > -0.05 && (
          <Sky
            sunPosition={sunDir.clone().multiplyScalar(100)}
            rayleigh={s.scattering * (s.weather === "clear" ? 1 : 0.3)}
            mieCoefficient={s.mie}
            mieDirectionalG={0.88}
            turbidity={s.weather === "clear" ? 2 : 12}
            distance={4000}
          />
        )}
        {rasterLook && s.stars && (
          <Stars radius={300} depth={60} count={2000} factor={5} fade speed={0.5} />
        )}
        <mesh ref={setSunMesh} position={sunDir.clone().multiplyScalar(220)}>
          <sphereGeometry args={[8, 16, 16]} />
          <meshBasicMaterial
            color={[3, 2.6, 1.8]}
            transparent
            opacity={sunDir.y > 0 ? 1 : 0}
            fog={false}
          />
        </mesh>
        <mesh position={sunDir.clone().multiplyScalar(-220)}>
          <sphereGeometry args={[5, 16, 16]} />
          <meshBasicMaterial color={[1.4, 1.5, 1.8]} fog={false} />
        </mesh>
        {rasterLook &&
          s.clouds &&
          cloudPlanes.map(({ position, rotation }, index) => (
            <mesh key={index} position={position} rotation-y={rotation}>
              <planeGeometry args={[320, 80]} />
              <shaderMaterial
                vertexShader="varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix*modelViewMatrix*vec4(position,1.0); }"
                fragmentShader={cloudFrag}
                uniforms={cloudU}
                transparent
                depthWrite={false}
                side={THREE.DoubleSide}
              />
            </mesh>
          ))}
      </group>
      {rasterLook && s.fog && <fogExp2 attach="fog" args={["#ffffff", s.fogDensity]} />}
      <hemisphereLight ref={hemi} groundColor="#3a3020" />
      <directionalLight
        ref={sun}
        castShadow
        shadow-bias={-0.0005}
        shadow-normalBias={0.05}
        shadow-camera-near={1}
        shadow-camera-far={200}
      />
      <pointLight
        ref={flashL}
        position={[10, 60, -10]}
        color="#cfd8ff"
        distance={0}
        decay={1}
        intensity={0}
      />
      <Terrain pathTracing={s.pathTracing} />
      {s.water && (
        <mesh
          ref={waterRef}
          position={[playerPosition.x, WATER + 0.08, playerPosition.z]}
          rotation-x={-Math.PI / 2}
          receiveShadow={enableShadows}
        >
          <planeGeometry args={[WATER_SPAN, WATER_SPAN, s.waterSegments, s.waterSegments]} />
          {rasterLook ? (
            <MeshReflectorMaterial
              mirror={Math.min((0.65 * s.reflection) / 1.4, 1)}
              resolution={preview ? Math.min(s.waterResolution, 256) : s.waterResolution}
              blur={preview ? [24, 10] : [48, 18]}
              mixBlur={0.3}
              mixStrength={(0.75 * s.reflection) / 1.4}
              depthScale={0.8}
              minDepthThreshold={0.2}
              maxDepthThreshold={1.1}
              roughness={0.03}
              metalness={0.2}
              normalMap={waterMaps.normal.texture}
              normalScale={waterNormalScale}
              distortionMap={waterMaps.distortion.texture}
              distortion={0.02}
              color="#7cd4e8"
              transparent={true}
              opacity={Math.min(s.waterOpacity, 0.45)}
            />
          ) : (
            <meshPhysicalMaterial
              color="#7cd4e8"
              transparent={true}
              opacity={0.38}
              transmission={0.92}
              ior={1.333}
              roughness={0.03}
              metalness={0.02}
              clearcoat={THREE.MathUtils.clamp(0.35 + s.reflection * 0.35, 0, 1)}
              clearcoatRoughness={THREE.MathUtils.clamp(
                0.08 + (1 - s.waterOpacity) * 0.25,
                0.03,
                0.5,
              )}
              normalMap={waterMaps.normal.texture}
              normalScale={pathWaterNormalScale}
            />
          )}
        </mesh>
      )}
      {precip && (
        <points geometry={partGeo}>
          <shaderMaterial
            vertexShader={partVert}
            fragmentShader={partFrag}
            uniforms={partU}
            transparent
            depthWrite={false}
          />
        </points>
      )}
      {rasterLook && s.fireflies && (
        <points geometry={flyGeo}>
          <shaderMaterial
            vertexShader={flyVert}
            fragmentShader={flyFrag}
            uniforms={flyU}
            transparent
            depthWrite={false}
            blending={THREE.AdditiveBlending}
          />
        </points>
      )}
      {s.torches &&
        torchList.map(([x, z], i) => {
          const y = Math.max(height(x, z), WATER) + 1;
          return (
            <group key={i} position={[x, y, z]}>
              <mesh position={[0, 0.1, 0]} castShadow={enableShadows}>
                <boxGeometry args={[0.15, 0.8, 0.15]} />
                <meshStandardMaterial color="#6b4a2b" />
              </mesh>
              <mesh position={[0, 0.6, 0]}>
                <boxGeometry args={[0.55, 0.55, 0.55]} />
                {preview ? (
                  <meshBasicMaterial color={[4, 1.4, 0.5]} />
                ) : (
                  <meshStandardMaterial
                    color={[4, 1.4, 0.5]}
                    emissive="#ff5a2a"
                    emissiveIntensity={6}
                  />
                )}
              </mesh>
              <pointLight
                ref={(l) => {
                  torchLights.current[i] = l;
                }}
                position={[0, 0.9, 0]}
                color="#ff6a30"
                distance={16}
                decay={1.6}
              />
            </group>
          );
        })}
      {!s.pathTracing && (
        <EffectComposer
          autoClear={false}
          multisampling={s.dpr >= 1.5 ? 4 : 0}
          enableNormalPass={s.ao}
        >
          <>{s.ao && <N8AO aoRadius={0.9} intensity={s.aoIntensity} distanceFalloff={1} />}</>
          <>
            {showGod && sunMesh && (
              <GodRays
                sun={sunMesh}
                samples={40}
                density={0.96}
                decay={0.93}
                weight={0.4}
                exposure={0.5}
                blur
              />
            )}
          </>
          <>
            {s.dof && <DepthOfField focusDistance={s.dofFocus} focalLength={0.03} bokehScale={4} />}
          </>
          <>
            {s.bloom && <Bloom intensity={s.bloomIntensity} luminanceThreshold={0.85} mipmapBlur />}
          </>
          <>
            {s.chroma && (
              <ChromaticAberration
                offset={new THREE.Vector2(s.chromaAmount, s.chromaAmount)}
                radialModulation={false}
                modulationOffset={0}
              />
            )}
          </>
          <HueSaturation hue={s.hue} saturation={s.saturation} />
          <BrightnessContrast contrast={s.contrast} />
          <ToneMapping mode={s.tonemap ? ToneMappingMode.ACES_FILMIC : ToneMappingMode.LINEAR} />
          <>{s.vignette && <Vignette darkness={s.vignetteAmount} offset={0.3} />}</>
          <>{s.grain && <Noise opacity={s.grainAmount} blendFunction={BlendFunction.OVERLAY} />}</>
        </EffectComposer>
      )}
      {s.pathTracing && <PathTracer />}
    </>
  );
}
