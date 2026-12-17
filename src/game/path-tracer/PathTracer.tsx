import { useEffect, useRef } from "react";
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
import { VOXEL_GRID, buildVoxelDistanceField, buildVoxelWindow, gridOrigin } from "./voxel-volume";
import type { WindowReply, WindowRequest } from "./voxel-worker";
import {
  DISPLAY_FRAGMENT,
  FULLSCREEN_VERTEX,
  GBUF_FRAGMENT,
  POST_FRAGMENT,
  RAY_FRAGMENT,
} from "./shaders";

const SAMPLE_CLAMP = 1.5;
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

  private readonly worker: Worker;
  private requestSeq = 0;
  private pendingId = 0;

  // Weather is eased on the frame clock instead of being read straight from the store:
  // a mode switch then fades over about a second and a half, and the shader never sees
  // a discontinuity that the denoiser would have to smear.
  private rainNow = 0;
  private windNow = 0;
  private lastUniformTime = 0;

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
    uRainFactor: { value: 0 },
    uWindFactor: { value: 0 },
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
    this.volume.needsUpdate = true;
    this.distField.needsUpdate = true;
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
      settings.ptResolutionScale,
    );
    this.ensureTargets(width, depth);

    this.writeUniforms(camera, settings, width, depth, settings.ptMaxBounces);
    this.renderGuide(gl);
    this.renderRayFrame(gl);
    this.present(gl, camera, settings);

    const state = useGame.getState();
    if (state.pathTracingStatus !== "active") state.setPathTracingStatus("active");
    return "active";
  }

  dispose() {
    this.worker.terminate();
    this.volume.dispose();
    this.distField.dispose();
    this.ray.dispose();
    this.gbuf.dispose();
    this.display.dispose();
    this.post.dispose();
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
    // nothing to come through. The screen-space sun position stays live because the
    // weather state itself is what the post pass needs to slant the streaks.
    const overcast = this.rainNow > 0.5;
    pu.uSunVisible.value = inFront && sunDir.y > -0.05 && !overcast ? 1 : 0;
    pu.uTime.value = performance.now() * 0.001;
    pu.uBloom.value = s.bloom ? 1 : 0;
    pu.uBloomIntensity.value = s.bloomIntensity;
    pu.uGodrays.value = s.godrays && !overcast ? 1 : 0;
    pu.uFlare.value = s.godrays && !overcast ? 1 : 0;
    pu.uRainFactor.value = this.rainNow;
    pu.uWindFactor.value = this.windNow;
  }
}

export function PathTracer() {
  const { gl, scene, camera } = useThree();
  const tracerRef = useRef<VoxelRayTracer | null>(null);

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
    tracerRef.current = tracer;
    useGame.getState().setPathTracingStatus("active");
    return () => {
      tracerRef.current = null;
      tracer.dispose();
    };
  }, [gl, camera]);

  useFrame(() => {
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
