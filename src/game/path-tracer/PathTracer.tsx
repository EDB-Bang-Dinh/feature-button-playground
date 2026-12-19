import { useEffect, useRef, useState } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";
import { useGame, WEATHER_MODES, type Settings } from "../settings";
import {
  TORCH_COUNT,
  WATER,
  WINDOW,
  height,
  skyColor,
  sunDirection,
  windowOrigin,
} from "../terrain";
import {
  VOXEL_GRID,
  buildSurfaceMap,
  buildVoxelDistanceField,
  buildVoxelWindow,
  gridOrigin,
} from "./voxel-volume";
import type { WindowReply, WindowRequest } from "./voxel-worker";
import {
  DISPLAY_FRAGMENT,
  FULLSCREEN_VERTEX,
  GBUF_FRAGMENT,
  POST_FRAGMENT,
  RAIN_FRAGMENT,
  RAIN_VERTEX,
  RAY_FRAGMENT,
} from "./shaders";

const SAMPLE_CLAMP = 1.5;
// Three resets is enough to know the driver will not carry this frame set; the fourth gives up
// on the tracer instead of rebuilding into another reset forever.
const MAX_CONTEXT_LOSSES = 3;
const MAX_PIXELS = 1920 * 1080;
const WATER_SURFACE_Y = WATER + 0.08;
const TORCH_FLAME_LIFT = 0.6;
const SUN_ANGULAR_RADIUS = 0.02;
// A torch slot that no torch fills: far enough below the world that its inverse
// square term contributes nothing.
const TORCH_OFF = -1000;
// The water absorption coefficient is per world unit; at full strength a few units
// of depth already cut the light to ~0, which made everything seen underwater black.
const WATER_ABSORB_SCALE = 0.015;
const TORCH_COLOR = new THREE.Color(1, 0.45, 0.16);
const QUAD_VERTICES = new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]);
// Rain is a fixed curtain of 3,000 streaks inside a 28-block disc around the eye, each
// one falling through a 48-block cycle. That is a third of what the fog covers, so the
// near drops are the ones you read as rain while the sheet of cloud and the haze carry
// the distance.
const RAIN_DROPS = 3000;
const RAIN_RADIUS = 28.0;
const RAIN_HEIGHT = 24.0;
const RAIN_FALL_SPEED = 26.0;
// Two triangles per drop, as corner offsets in [-1, 1]: the quad is built in the vertex
// shader so a streak can lean with the wind and still face the camera.
const RAIN_CORNERS = new Float32Array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1]);
const RAIN_QUAD_POSITIONS = new Float32Array(RAIN_CORNERS.length * 1.5);

// Deterministic scatter of the curtain. A drop's identity has to survive from frame to
// frame, and a pattern that changed between loads would be the same kind of bug as one
// that changed between frames, so the seeds come from a hash rather than from a roll.
function rainSeeds(): Float32Array {
  const out = new Float32Array(RAIN_DROPS * 2);
  for (let i = 0; i < RAIN_DROPS; i++) {
    const a = Math.sin(i * 127.1) * 43758.5453;
    const b = Math.sin((i + 31.7) * 269.5) * 18732.1137;
    out[i * 2] = a - Math.floor(a);
    out[i * 2 + 1] = b - Math.floor(b);
  }
  return out;
}

function disableRayTracing() {
  const state = useGame.getState();
  state.setPathTracingStatus("error");
  state.set({ pathTracing: false });
}

// Render at a fraction of the canvas (user quality), capped to Full-HD so an
// RTX 3050 stays smooth; keep the aspect ratio when clamping.
function computeRenderSize(cssWidth: number, cssHeight: number, scale: number) {
  let w = Math.max(1, Math.round(cssWidth * scale));
  let h = Math.max(1, Math.round(cssHeight * scale));
  const pixels = w * h;
  if (pixels > MAX_PIXELS) {
    const f = Math.sqrt(MAX_PIXELS / pixels);
    w = Math.max(1, Math.floor(w * f));
    h = Math.max(1, Math.floor(h * f));
  }
  return { width: w, height: h };
}

function setVec3(target: THREE.Vector3, color: THREE.Color, scale = 1) {
  target.set(color.r * scale, color.g * scale, color.b * scale);
}

function createFloatTarget(width: number, depth: number) {
  return new THREE.WebGLRenderTarget(width, depth, {
    type: THREE.FloatType,
    format: THREE.RGBAFormat,
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    depthBuffer: false,
    stencilBuffer: false,
  });
}

function createByteTarget(width: number, depth: number) {
  return new THREE.WebGLRenderTarget(width, depth, {
    type: THREE.UnsignedByteType,
    format: THREE.RGBAFormat,
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    depthBuffer: false,
    stencilBuffer: false,
  });
}

function createQuadScene(geometry: THREE.BufferGeometry, material: THREE.ShaderMaterial) {
  const quadScene = new THREE.Scene();
  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false;
  quadScene.add(mesh);
  return quadScene;
}

class VoxelRayTracer {
  // The window of voxels the tracer marches, anchored to a chunk boundary and
  // re-centred on the player as they walk. Its contents and its distance field
  // are rebuilt in a worker because a full rebuild costs a few hundred ms.
  private originX: number;
  private originZ: number;

  private readonly volume = new THREE.Data3DTexture(
    new Uint8Array(VOXEL_GRID.x * VOXEL_GRID.y * VOXEL_GRID.z * 4),
    VOXEL_GRID.x,
    VOXEL_GRID.y,
    VOXEL_GRID.z,
  );

  // Distance to the nearest solid cell for every cell of the same grid. The
  // shadow march reads it to get a smooth penumbra out of the voxel geometry.
  private readonly distField = new THREE.Data3DTexture(
    new Uint16Array(VOXEL_GRID.x * VOXEL_GRID.y * VOXEL_GRID.z * 4),
    VOXEL_GRID.x,
    VOXEL_GRID.y,
    VOXEL_GRID.z,
  );

  // Top face of every column of the window, one byte each. The rain pass stops a drop at
  // it, which is the only way a particle knows where the ground is without walking the
  // voxel grid: the drops are drawn by the rasterizer, not by the tracer.
  private readonly surfaceMap = new THREE.DataTexture(
    new Uint8Array(VOXEL_GRID.x * VOXEL_GRID.z * 4),
    VOXEL_GRID.x,
    VOXEL_GRID.z,
  );

  private readonly rainUniforms = {
    uTime: { value: 0 },
    uRainFactor: { value: 0 },
    uWindFactor: { value: 0 },
    uRainRadius: { value: RAIN_RADIUS },
    uRainHeight: { value: RAIN_HEIGHT },
    uFallSpeed: { value: RAIN_FALL_SPEED },
    uGridOrigin: { value: new THREE.Vector3() },
    uWaterCenter: { value: new THREE.Vector2() },
    uWaterOn: { value: 1 },
    uWaterY: { value: WATER_SURFACE_Y },
    uResolution: { value: new THREE.Vector2(1, 1) },
    uGBuffer: { value: null as THREE.Texture | null },
    uSurface: { value: this.surfaceMap },
  };

  private readonly rainMaterial = new THREE.ShaderMaterial({
    uniforms: this.rainUniforms,
    vertexShader: RAIN_VERTEX,
    fragmentShader: RAIN_FRAGMENT,
    glslVersion: THREE.GLSL3,
    transparent: true,
    depthTest: false,
    depthWrite: false,
  });

  private readonly rainGeometry = new THREE.InstancedBufferGeometry();
  private readonly rainScene: THREE.Scene;

  private readonly worker: Worker;
  private requestSeq = 0;
  private pendingId = 0;

  // Weather is eased on the frame clock instead of being read straight from the store:
  // a mode switch then fades over about a second and a half, and the shader never sees
  // a discontinuity that the denoiser would have to smear.
  private rainNow = 0;
  private windNow = 0;
  // Rain is decoration, so a pass that threw once is dropped for the session instead of being
  // allowed to take the traced frame down with it.
  rainBroken = false;
  // Set by the component when the browser reports the context gone. Every gl call on a lost
  // context is a silent no-op, so continuing to march is pure overhead and what makes the tab
  // look hung; the render loop stops issuing work instead.
  contextLost = false;
  // Lets the frame probe below push a line into the startup badge; set by the component.
  onDiagnostic: ((line: string) => void) | null = null;
  private probeFrames = 0;
  private probeDone = false;
  private lastUniformTime = 0;
  // Windows resets a context whose GPU submission crosses the TDR watchdog (~2 s), and the frame
  // most likely to cross it is an early one: the driver links every program on first use, and the
  // first frames are also the ones nobody has measured yet. So the internal buffer starts small.
  // A restored context rebuilds the tracer, which restarts the ramp for the new driver.
  private warmFrames = 0;
  private warmScaleValue = 0.5;
  private lastFrameStart = 0;
  private static readonly WARM_FRAMES = 24;

  // The gap between submissions is the only signal about how long the GPU spent that does not
  // itself block on the driver, which is the thing being avoided. Over ~120 ms per frame is the
  // profile of a machine about to lose the context, so it goes back to the cheap size instead of
  // climbing into the watchdog; otherwise the scale grows by 0.15 every six frames and reaches
  // full size within WARM_FRAMES measured frames, so the ramp cannot park the resolution control
  // permanently below what the panel asks for.
  private warmScale(): number {
    const now = performance.now();
    const interval = this.lastFrameStart ? now - this.lastFrameStart : 0;
    this.lastFrameStart = now;
    if (interval > 120) {
      this.warmScaleValue = 0.5;
      this.warmFrames = 0;
      return this.warmScaleValue;
    }
    this.warmFrames++;
    if (this.warmFrames >= VoxelRayTracer.WARM_FRAMES) {
      this.warmScaleValue = 1;
    } else if (this.warmFrames % 6 === 0) {
      this.warmScaleValue = Math.min(1, this.warmScaleValue + 0.15);
    }
    return this.warmScaleValue;
  }

  private readonly traceUniforms = {
    uVolume: { value: this.volume },
    uDist: { value: this.distField },
    uGridOrigin: { value: new THREE.Vector3() },
    uWaterCenter: { value: new THREE.Vector2() },
    uCamPos: { value: new THREE.Vector3() },
    uCamForward: { value: new THREE.Vector3() },
    uCamRight: { value: new THREE.Vector3() },
    uCamUp: { value: new THREE.Vector3() },
    uTanHalfFov: { value: 1 },
    uAspect: { value: 1 },
    uRenderSize: { value: new THREE.Vector2(1, 1) },
    uSampleClamp: { value: SAMPLE_CLAMP },
    uMaxBounces: { value: 4 },
    uLightDir: { value: new THREE.Vector3(0, 1, 0) },
    uLightColor: { value: new THREE.Vector3() },
    uSunRadius: { value: SUN_ANGULAR_RADIUS },
    uSkyHorizon: { value: new THREE.Vector3() },
    uSkyZenith: { value: new THREE.Vector3() },
    uGroundColor: { value: new THREE.Vector3() },
    uDayFactor: { value: 0.5 },
    uWaterOn: { value: 1 },
    uWaterY: { value: WATER_SURFACE_Y },
    uWaterAbsorb: { value: new THREE.Vector3() },
    uWaterAmbient: { value: new THREE.Vector3() },
    uTime: { value: 0 },
    uWaveAmp: { value: 0.05 },
    uRainFactor: { value: 0 },
    uWindFactor: { value: 0 },
    uTorchPos: {
      value: Array.from({ length: TORCH_COUNT }, () => new THREE.Vector3(0, TORCH_OFF, 0)),
    },
    uTorchColor: { value: new THREE.Vector3() },
    uTorchEmission: { value: new THREE.Vector3() },
  };

  // The ray-traced pass is deterministic: one frame is already the final
  // picture, so there is nothing to accumulate.
  private readonly ray = new THREE.ShaderMaterial({
    uniforms: this.traceUniforms,
    vertexShader: FULLSCREEN_VERTEX,
    fragmentShader: RAY_FRAGMENT,
    glslVersion: THREE.GLSL3,
    depthTest: false,
    depthWrite: false,
  });

  // The guide-buffer pass reuses traceUniforms (camera, volume, grid, water), so
  // a single writeUniforms call keeps both passes consistent.
  private readonly gbuf = new THREE.ShaderMaterial({
    uniforms: this.traceUniforms,
    vertexShader: FULLSCREEN_VERTEX,
    fragmentShader: GBUF_FRAGMENT,
    glslVersion: THREE.GLSL3,
    depthTest: false,
    depthWrite: false,
  });

  private readonly displayUniforms = {
    uAccum: { value: null as THREE.Texture | null },
    uGBuffer: { value: null as THREE.Texture | null },
    uAccumSize: { value: new THREE.Vector2(1, 1) },
    uExposure: { value: 1 },
    uDenoise: { value: 1 },
  };

  private readonly display = new THREE.ShaderMaterial({
    uniforms: this.displayUniforms,
    vertexShader: FULLSCREEN_VERTEX,
    fragmentShader: DISPLAY_FRAGMENT,
    glslVersion: THREE.GLSL3,
    depthTest: false,
    depthWrite: false,
  });

  private readonly postUniforms = {
    uPT: { value: null as THREE.Texture | null },
    uGBuffer: { value: null as THREE.Texture | null },
    uResolution: { value: new THREE.Vector2(1, 1) },
    uSunScreen: { value: new THREE.Vector2(0.5, 0.5) },
    uSunVisible: { value: 0 },
    uTime: { value: 0 },
    uBloom: { value: 1 },
    uBloomIntensity: { value: 0.4 },
    uGodrays: { value: 1 },
    uFlare: { value: 1 },
  };

  private readonly post = new THREE.ShaderMaterial({
    uniforms: this.postUniforms,
    vertexShader: FULLSCREEN_VERTEX,
    fragmentShader: POST_FRAGMENT,
    glslVersion: THREE.GLSL3,
    depthTest: false,
    depthWrite: false,
  });

  private readonly quad = new THREE.BufferGeometry();
  private readonly rayScene: THREE.Scene;
  private readonly gbufScene: THREE.Scene;
  private readonly displayScene: THREE.Scene;
  private readonly postScene: THREE.Scene;
  private readonly quadCamera = new THREE.Camera();
  private target: THREE.WebGLRenderTarget | null = null;
  private gbuffer: THREE.WebGLRenderTarget | null = null;
  private sceneTarget: THREE.WebGLRenderTarget | null = null;
  private readonly sunWorld = new THREE.Vector3();
  private readonly sunView = new THREE.Vector3();

  constructor(center: THREE.Vector3) {
    this.originX = windowOrigin(center.x);
    this.originZ = windowOrigin(center.z);
    const built = buildVoxelWindow(this.originX, this.originZ);
    (this.volume.image as { data: Uint8Array }).data = built.volume;
    (this.distField.image as { data: Uint16Array }).data = buildVoxelDistanceField(built.solid);
    (this.surfaceMap.image as { data: Uint8Array }).data = buildSurfaceMap(built.solid);
    this.applyTorches([]);
    this.traceUniforms.uGridOrigin.value.copy(gridOrigin(this.originX, this.originZ));
    this.traceUniforms.uWaterCenter.value.set(this.originX + WINDOW / 2, this.originZ + WINDOW / 2);

    this.volume.format = THREE.RGBAFormat;
    this.volume.type = THREE.UnsignedByteType;
    this.volume.minFilter = THREE.NearestFilter;
    this.volume.magFilter = THREE.NearestFilter;
    this.volume.generateMipmaps = false;
    this.volume.unpackAlignment = 1;
    this.volume.needsUpdate = true;
    this.distField.format = THREE.RGBAFormat;
    this.distField.type = THREE.HalfFloatType;
    this.distField.minFilter = THREE.LinearFilter;
    this.distField.magFilter = THREE.LinearFilter;
    this.distField.generateMipmaps = false;
    this.distField.unpackAlignment = 1;
    this.distField.needsUpdate = true;
    this.surfaceMap.format = THREE.RGBAFormat;
    this.surfaceMap.type = THREE.UnsignedByteType;
    this.surfaceMap.minFilter = THREE.NearestFilter;
    this.surfaceMap.magFilter = THREE.NearestFilter;
    this.surfaceMap.generateMipmaps = false;
    this.surfaceMap.unpackAlignment = 1;
    this.surfaceMap.needsUpdate = true;

    // The curtain: one instance per drop, and the quad itself built in the vertex shader
    // so a streak can lean with the wind and stay glued to the world it falls through.
    this.rainGeometry.setAttribute(
      "position",
      new THREE.BufferAttribute(RAIN_QUAD_POSITIONS, 3),
    );
    this.rainGeometry.setAttribute("corner", new THREE.BufferAttribute(RAIN_CORNERS, 2));
    this.rainGeometry.setAttribute("aSeed", new THREE.InstancedBufferAttribute(rainSeeds(), 2));
    this.rainGeometry.instanceCount = RAIN_DROPS;
    const rainMesh = new THREE.Mesh(this.rainGeometry, this.rainMaterial);
    rainMesh.frustumCulled = false;
    this.rainScene = new THREE.Scene();
    this.rainScene.add(rainMesh);

    this.quad.setAttribute("position", new THREE.BufferAttribute(QUAD_VERTICES, 3));
    this.rayScene = createQuadScene(this.quad, this.ray);
    this.gbufScene = createQuadScene(this.quad, this.gbuf);
    this.displayScene = createQuadScene(this.quad, this.display);
    this.postScene = createQuadScene(this.quad, this.post);

    this.worker = new Worker(new URL("./voxel-worker.ts", import.meta.url), { type: "module" });
    this.worker.onmessage = (event: MessageEvent<WindowReply>) => this.applyWindow(event.data);
  }

  private applyWindow(reply: WindowReply) {
    this.pendingId = 0;
    (this.volume.image as { data: Uint8Array }).data = reply.volume;
    (this.distField.image as { data: Uint16Array }).data = reply.dist;
    (this.surfaceMap.image as { data: Uint8Array }).data = reply.surface;
    this.volume.needsUpdate = true;
    this.distField.needsUpdate = true;
    this.surfaceMap.needsUpdate = true;
    this.originX = reply.originX;
    this.originZ = reply.originZ;
    this.traceUniforms.uGridOrigin.value.copy(gridOrigin(reply.originX, reply.originZ));
    this.traceUniforms.uWaterCenter.value.set(
      reply.originX + WINDOW / 2,
      reply.originZ + WINDOW / 2,
    );
    this.applyTorches(reply.torches);
  }

  private applyTorches(torches: [number, number][]) {
    const slots = this.traceUniforms.uTorchPos.value as THREE.Vector3[];
    slots.forEach((slot, i) => {
      const torch = torches[i];
      if (!torch) {
        slot.set(0, TORCH_OFF, 0);
        return;
      }
      const [x, z] = torch;
      slot.set(x, Math.max(height(x, z), WATER) + 1 + TORCH_FLAME_LIFT, z);
    });
  }

  // Walking across a chunk boundary moves the window, so the voxel box and its
  // distance field are rebuilt for the new centre. Only one request is in flight
  // at a time; the previous window keeps rendering until the new one arrives.
  private streamWindow(camera: THREE.PerspectiveCamera) {
    const wantedX = windowOrigin(camera.position.x);
    const wantedZ = windowOrigin(camera.position.z);
    if (wantedX === this.originX && wantedZ === this.originZ) return;
    // One request in flight; 0 means the previous window already landed.
    if (this.pendingId !== 0) return;
    const id = ++this.requestSeq;
    this.pendingId = id;
    const request: WindowRequest = { id, originX: wantedX, originZ: wantedZ };
    this.worker.postMessage(request);
  }

  render(gl: THREE.WebGLRenderer, camera: THREE.PerspectiveCamera, settings: Settings): "active" {
    const cssWidth = gl.domElement.width;
    const cssHeight = gl.domElement.height;

    camera.updateMatrixWorld();
    this.streamWindow(camera);

    const { width, height: depth } = computeRenderSize(
      cssWidth,
      cssHeight,
      settings.ptResolutionScale * this.warmScale(),
    );
    this.ensureTargets(width, depth);

    this.writeUniforms(camera, settings, width, depth, settings.ptMaxBounces);
    this.renderGuide(gl);
    this.renderRayFrame(gl);
    this.present(gl, camera, settings);
    this.renderRain(gl, camera);
    this.probeFrame(gl);

    const state = useGame.getState();
    if (state.pathTracingStatus !== "active") state.setPathTracingStatus("active");
    return "active";
  }

  dispose() {
    this.worker.terminate();
    this.volume.dispose();
    this.distField.dispose();
    this.surfaceMap.dispose();
    this.ray.dispose();
    this.gbuf.dispose();
    this.display.dispose();
    this.post.dispose();
    this.rainMaterial.dispose();
    this.rainGeometry.dispose();
    this.quad.dispose();
    this.target?.dispose();
    this.target = null;
    this.gbuffer?.dispose();
    this.gbuffer = null;
    this.sceneTarget?.dispose();
    this.sceneTarget = null;
  }

  private ensureTargets(width: number, depth: number) {
    const t = this.target;
    if (t && t.width === width && t.height === depth && this.gbuffer) return;
    t?.dispose();
    this.target = createFloatTarget(width, depth);
    this.gbuffer?.dispose();
    this.gbuffer = createByteTarget(width, depth);
  }

  private writeUniforms(
    camera: THREE.PerspectiveCamera,
    s: Settings,
    width: number,
    depth: number,
    bounces: number,
  ) {
    const u = this.traceUniforms;
    const m = camera.matrixWorld;
    const camPos = u.uCamPos.value.setFromMatrixPosition(m);
    const camRight = u.uCamRight.value.setFromMatrixColumn(m, 0);
    const camUp = u.uCamUp.value.setFromMatrixColumn(m, 1);
    const camForward = u.uCamForward.value.setFromMatrixColumn(m, 2).negate();
    const tanHalfFov = Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2);
    const aspect = width / depth;
    u.uTanHalfFov.value = tanHalfFov;
    u.uAspect.value = aspect;
    u.uRenderSize.value.set(width, depth);
    u.uMaxBounces.value = bounces;
    u.uSampleClamp.value = SAMPLE_CLAMP;

    const sunDir = sunDirection(s.time);
    const day = sunDir.y > 0;
    const lightDir = day ? sunDir : sunDir.clone().negate();
    const dim = s.weather === "storm" ? 0.2 : s.weather === "clear" ? 1 : 0.45;
    const glow = THREE.MathUtils.clamp(Math.abs(sunDir.y) * 4, 0, 1);
    const sunHeat = THREE.MathUtils.clamp(sunDir.y * 3, 0, 1);
    const lightColor = day
      ? new THREE.Color(1, 0.6 + 0.4 * sunHeat, 0.4 + 0.55 * sunHeat).multiplyScalar(
          s.sunIntensity * glow * dim,
        )
      : new THREE.Color(0.6, 0.7, 1).multiplyScalar(s.moonIntensity * glow * dim);
    u.uLightDir.value.copy(lightDir);
    setVec3(u.uLightColor.value, lightColor);

    const brightness = THREE.MathUtils.clamp(sunDir.y * 2 + 0.15, 0.05, 1);
    const sky = skyColor(sunDir.y, s.weather);
    const zenith = new THREE.Color(0.18, 0.34, 0.7).multiplyScalar(brightness).lerp(sky, 0.35);
    setVec3(u.uSkyHorizon.value, sky, s.ambient * 0.65);
    setVec3(u.uSkyZenith.value, zenith, s.ambient * 0.65);
    setVec3(
      u.uGroundColor.value,
      new THREE.Color(0.12, 0.1, 0.07),
      s.ambient * (0.3 + 0.7 * brightness),
    );
    u.uDayFactor.value = THREE.MathUtils.clamp(sunDir.y * 2.0 + 0.2, 0.0, 1.0);

    const waterColor = new THREE.Color(s.waterColor);
    const absorbStrength = (0.5 + 1.5 * s.waterOpacity) * WATER_ABSORB_SCALE;
    u.uWaterOn.value = s.water ? 1 : 0;
    u.uWaterAbsorb.value.set(
      (1 - waterColor.r) * absorbStrength + 0.02,
      (1 - waterColor.g) * absorbStrength + 0.02,
      (1 - waterColor.b) * absorbStrength + 0.02,
    );
    setVec3(u.uWaterAmbient.value, waterColor, 0.6 * brightness);

    const now = performance.now();
    const elapsed = this.lastUniformTime ? Math.min((now - this.lastUniformTime) / 1000, 0.25) : 0;
    this.lastUniformTime = now;
    const mode = WEATHER_MODES[s.weatherMode];
    const ease = 1 - Math.exp(-elapsed * 2.2);
    this.rainNow += (mode.rain - this.rainNow) * ease;
    this.windNow += (mode.wind - this.windNow) * ease;

    u.uTime.value = now * 0.001;
    u.uWaveAmp.value = s.water ? THREE.MathUtils.clamp(0.03 + s.waveIntensity * 0.1, 0, 0.26) : 0;
    u.uRainFactor.value = this.rainNow;
    u.uWindFactor.value = this.windNow;

    const nightFactor = 1 - THREE.MathUtils.smoothstep(sunDir.y, -0.1, 0.15);
    const torchOn = s.torches ? 1 : 0;
    // Keep the glow blocks lit even at sunset (not only at night) so their warm
    // red light bleeds onto the terrain and trees.
    const torchGlow = torchOn * (0.6 + 1.6 * nightFactor);
    setVec3(u.uTorchColor.value, TORCH_COLOR, torchGlow);
    u.uTorchEmission.value.set(1, 0.42, 0.16).multiplyScalar(torchGlow * 5.0);
  }

  private renderGuide(gl: THREE.WebGLRenderer) {
    if (!this.gbuffer) return;
    gl.setRenderTarget(this.gbuffer);
    gl.render(this.gbufScene, this.quadCamera);
  }

  // One deterministic ray-traced frame: it is the final picture right away.
  private renderRayFrame(gl: THREE.WebGLRenderer) {
    if (!this.target) return;
    gl.setRenderTarget(this.target);
    gl.render(this.rayScene, this.quadCamera);
  }

  private ensureSceneTarget(width: number, height: number) {
    const t = this.sceneTarget;
    if (t && t.width === width && t.height === height) return;
    t?.dispose();
    // Mipmaps: the god-ray march reads a blurred mip of this buffer, otherwise
    // single hot pixels of the sky get stretched into blocky shafts.
    this.sceneTarget = new THREE.WebGLRenderTarget(width, height, {
      type: THREE.UnsignedByteType,
      format: THREE.RGBAFormat,
      minFilter: THREE.LinearMipmapLinearFilter,
      magFilter: THREE.LinearFilter,
      generateMipmaps: true,
      depthBuffer: false,
      stencilBuffer: false,
    });
  }

  private present(gl: THREE.WebGLRenderer, camera: THREE.PerspectiveCamera, s: Settings) {
    if (!this.target) return;
    const source = this.target;
    this.displayUniforms.uAccum.value = source.texture;
    this.displayUniforms.uGBuffer.value = this.gbuffer?.texture ?? null;
    this.displayUniforms.uAccumSize.value.set(source.width, source.height);
    this.displayUniforms.uExposure.value = s.exposure;
    this.displayUniforms.uDenoise.value = s.ptDenoiser ? 1 : 0;

    const cssWidth = gl.domElement.width;
    const cssHeight = gl.domElement.height;
    this.ensureSceneTarget(cssWidth, cssHeight);

    // Render the tonemapped result into an offscreen buffer so the post pass
    // can read it for bloom / god rays / lens flare.
    gl.setRenderTarget(this.sceneTarget);
    gl.render(this.displayScene, this.quadCamera);

    this.applyPostUniforms(camera, s, this.sceneTarget!.texture, cssWidth, cssHeight);

    gl.setRenderTarget(null);
    gl.render(this.postScene, this.quadCamera);
  }

  // Rain is the only pass that draws geometry instead of a fullscreen quad, so it goes on
  // last, over the finished frame, and it is skipped entirely while the sky is dry: three
  // thousand streaks cost nothing next to the march, but a pass is not free either.
  private renderRain(gl: THREE.WebGLRenderer, camera: THREE.PerspectiveCamera) {
    if (this.rainNow < 0.01 || this.rainBroken) return;
    // Under the surface the curtain is above the roof of the lake, not in front of the eye.
    if (camera.position.y < this.traceUniforms.uWaterY.value) return;
    const u = this.rainUniforms;
    const t = this.traceUniforms;
    u.uTime.value = t.uTime.value;
    u.uRainFactor.value = this.rainNow;
    u.uWindFactor.value = this.windNow;
    u.uGridOrigin.value.copy(t.uGridOrigin.value);
    u.uWaterCenter.value.copy(t.uWaterCenter.value);
    u.uWaterOn.value = t.uWaterOn.value;
    u.uWaterY.value = t.uWaterY.value;
    u.uResolution.value.set(gl.domElement.width, gl.domElement.height);
    u.uGBuffer.value = this.gbuffer?.texture ?? null;
    // The post pass already filled the canvas; clearing here would erase the frame and
    // leave the drops floating on the renderer's background colour.
    const autoClear = gl.autoClear;
    gl.autoClear = false;
    try {
      gl.render(this.rainScene, camera);
    } catch (error) {
      // A pass that throws once will throw on every frame, and letting it would take the
      // whole tracer down with it, so the curtain is dropped and the frame is kept.
      console.error("Rain pass disabled after a draw failure.", error);
      this.rainBroken = true;
    }
    gl.autoClear = autoClear;
  }

  // A canvas showing only the page background has several causes that look identical from the
  // outside: nothing was painted (the clear colour is transparent, so the page shows through),
  // the radiance is hot enough that the tonemapper saturates every pixel, the eye is under the
  // water plane and every ray returns the same ambient colour, or the geometry is missing and
  // every ray leaves through the sky. Three rows of pixels read back after the frame is drawn
  // separate them, and the numbers go in the badge next to the shader report.
  // The read forces a GPU sync, so this runs on a handful of early frames and then stops.
  private probeFrame(gl: THREE.WebGLRenderer) {
    if (this.probeDone) return;
    const canvas = gl.domElement;
    const target = this.target;
    const width = canvas.width;
    const height = canvas.height;
    if (++this.probeFrames < 5 || !target || !width || !height) return;
    const restore = gl.getRenderTarget();
    const context = gl.getContext();
    // Bottom-up rows: the ground band, the horizon, the sky.
    const rows: [string, number][] = [["ground", 0.15], ["mid", 0.5], ["sky", 0.85]];
    const painted = new Uint8Array(width * 4);
    const radiance = new Float32Array(4);
    const lines: string[] = [];
    let flat = true;
    for (const [name, at] of rows) {
      const y = Math.min(height - 1, Math.floor(height * at));
      context.readPixels(0, y, width, 1, context.RGBA, context.UNSIGNED_BYTE, painted);
      let lo = 255;
      let hi = 0;
      let alpha = 255;
      for (let i = 0; i < painted.length; i += 16) {
        for (let c = 0; c < 3; c++) {
          const v = painted[i + c]!;
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
        if (painted[i + 3]! < alpha) alpha = painted[i + 3]!;
      }
      if (lo < 248 || alpha < 250) flat = false;
      const ry = Math.min(target.height - 1, y === 0 ? 0 : Math.round((y / height) * target.height));
      gl.readRenderTargetPixels(target, target.width >> 1, ry, 1, 1, radiance);
      lines.push(
        `${name}(${lo}-${hi}a${alpha}) rt(${radiance[0]!.toFixed(2)},${radiance[1]!.toFixed(2)},${radiance[2]!.toFixed(2)})`,
      );
    }
    gl.setRenderTarget(restore);
    // Several frames, so a white screen that only settles after the day clock has moved is
    // still caught; the first flat one ends the probe.
    if (!flat) {
      if (this.probeFrames > 60) this.probeDone = true;
      return;
    }
    this.probeDone = true;
    const t = this.traceUniforms;
    const cam = t.uCamPos.value;
    const report =
      `flat white frame — ${lines.join(" ")} | ` +
      `cam(${cam.x.toFixed(1)},${cam.y.toFixed(1)},${cam.z.toFixed(1)}) ` +
      `waterY=${t.uWaterY.value.toFixed(1)} ` +
      `day=${t.uDayFactor.value.toFixed(2)} window(${this.originX},${this.originZ})`;
    console.error(`Ray tracer painted the whole canvas white.
${report}
rt(...) is the traced radiance before tonemapping; row(a-b) is the canvas range on that row and a is its alpha.`);
    this.onDiagnostic?.(report);
  }

  // Shared setup for the screen-space post pass: the sun position in screen
  // space drives god rays and the lens flare.
  private applyPostUniforms(
    camera: THREE.PerspectiveCamera,
    s: Settings,
    source: THREE.Texture,
    cssWidth: number,
    cssHeight: number,
  ) {
    const sunDir = sunDirection(s.time);
    this.sunWorld.copy(camera.position).addScaledVector(sunDir, 500);
    camera.updateMatrixWorld();
    camera.matrixWorldInverse.copy(camera.matrixWorld).invert();
    this.sunView.copy(this.sunWorld).applyMatrix4(camera.matrixWorldInverse);
    const inFront = this.sunView.z < 0;
    this.sunWorld.project(camera);
    const pu = this.postUniforms;
    pu.uPT.value = source;
    pu.uGBuffer.value = this.gbuffer?.texture ?? null;
    pu.uResolution.value.set(cssWidth, cssHeight);
    pu.uSunScreen.value.set(this.sunWorld.x * 0.5 + 0.5, this.sunWorld.y * 0.5 + 0.5);
    // Under rain the sun is behind a sheet, so the shafts and the lens ghosts have
    // nothing to come through.
    const overcast = this.rainNow > 0.5;
    pu.uSunVisible.value = inFront && sunDir.y > -0.05 && !overcast ? 1 : 0;
    pu.uTime.value = performance.now() * 0.001;
    pu.uBloom.value = s.bloom ? 1 : 0;
    pu.uBloomIntensity.value = s.bloomIntensity;
    // POST draws straight to the canvas, so the resolution ramp does not shrink it: its god-ray
    // march is a hundred texture fetches per display pixel, which on a weak GPU is a heavier
    // submission than the ray pass at a quarter of the pixels. It waits for the ramp to finish —
    // the panel control is untouched, only the first second of the session is.
    const warm = this.warmScaleValue < 1;
    pu.uGodrays.value = s.godrays && !overcast && !warm ? 1 : 0;
    pu.uFlare.value = s.godrays && !overcast && !warm ? 1 : 0;
  }
}

export function PathTracer() {
  const { gl, scene, camera } = useThree();
  const tracerRef = useRef<VoxelRayTracer | null>(null);
  const contextLostRef = useRef(false);
  const lossCountRef = useRef(0);
  const badgeRef = useRef<HTMLDivElement | null>(null);
  // Bumped when the browser hands a new context back, which rebuilds the tracer from scratch:
  // the render targets and the uploaded volume belong to the dead one and cannot be reused.
  const [contextRevision, setContextRevision] = useState(0);

  useEffect(() => {
    const context = gl.getContext();
    const supportsFloatTargets =
      context instanceof WebGL2RenderingContext &&
      context.getExtension("EXT_color_buffer_float") !== null;
    if (!supportsFloatTargets) {
      disableRayTracing();
      return;
    }

    let tracer: VoxelRayTracer;
    try {
      tracer = new VoxelRayTracer(camera.position);
    } catch (error) {
      console.error(
        "Ray tracer failed to initialize; falling back to rasterized rendering.",
        error,
      );
      disableRayTracing();
      return;
    }
    // Only ever added, and only when something is already broken: a canvas that paints nothing
    // leaves the page background showing, so the reason has to be readable without devtools. It
    // outlives the effect on purpose — a context loss rebuilds the tracer, and the line that
    // explains why must not be swept away by the rebuild.
    const report = (line: string) => {
      if (!badgeRef.current) {
        const el = document.createElement("div");
        el.style.cssText =
          "position:fixed;top:8px;left:8px;z-index:9999;max-width:60vw;padding:6px 8px;" +
          "background:rgba(120,20,20,.92);color:#fff;font:12px/1.4 monospace;white-space:pre-wrap;";
        (gl.domElement.parentElement ?? document.body).appendChild(el);
        badgeRef.current = el;
      }
      const el = badgeRef.current;
      el.textContent = el.textContent ? `${el.textContent}\n${line}` : line;
    };
    tracer.onDiagnostic = report;
    // A lost context is the one failure that produces no shader log at all: getShaderInfoLog
    // returns empty because the object it would read is already gone, and every program looks
    // "rejected". preventDefault is what *permits* the browser to hand one back; the loop is
    // stopped in useFrame so nothing is submitted to the dead one.
    const lose = (event: Event) => {
      event.preventDefault();
      if (contextLostRef.current) return;
      contextLostRef.current = true;
      tracer.contextLost = true;
      lossCountRef.current++;
      console.error(`WebGL context lost (${lossCountRef.current}); ray tracing paused.`);
      report(
        `WebGL context lost #${lossCountRef.current} — render loop paused, ` +
          (lossCountRef.current >= MAX_CONTEXT_LOSSES
            ? "too many resets, switching to raster."
            : "waiting for the GPU to come back."),
      );
      // A driver that resets repeatedly is not going to be fixed by retrying: each rebuild
      // re-links every program and risks the next reset, so after a few the tracer steps aside
      // and the raster path keeps the app usable.
      if (lossCountRef.current >= MAX_CONTEXT_LOSSES) disableRayTracing();
    };
    contextLostRef.current = false;
    tracerRef.current = tracer;
    const regain = () => setContextRevision((n) => n + 1);
    gl.domElement.addEventListener("webglcontextlost", lose);
    gl.domElement.addEventListener("webglcontextrestored", regain);
    useGame.getState().setPathTracingStatus("active");
    return () => {
      gl.domElement.removeEventListener("webglcontextlost", lose);
      gl.domElement.removeEventListener("webglcontextrestored", regain);
      tracer.onDiagnostic = null;
      tracerRef.current = null;
      tracer.dispose();
    };
  }, [gl, camera, contextRevision]);

  // The badge is the only report a hung-tab user can hand back, so it leaves with the component,
  // not with each context.
  useEffect(
    () => () => {
      badgeRef.current?.remove();
      badgeRef.current = null;
    },
    [],
  );

  useFrame(() => {
    const context = gl.getContext();
    if (contextLostRef.current || context.isContextLost()) {
      contextLostRef.current = true;
      if (tracerRef.current) tracerRef.current.contextLost = true;
      // gl.render would be equally dead here, so the frame is left alone rather than
      // re-issued as raster work that cannot reach the canvas either.
      return;
    }
    const tracer = tracerRef.current;
    if (!tracer) {
      gl.render(scene, camera);
      return;
    }
    try {
      tracer.render(gl, camera as THREE.PerspectiveCamera, useGame.getState());
    } catch (error) {
      console.error("Ray tracer failed; falling back to rasterized rendering.", error);
      disableRayTracing();
    }
  }, 1);

  return null;
}
