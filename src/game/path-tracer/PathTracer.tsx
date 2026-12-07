import { useEffect, useRef } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";
import { useGame, usePTStats, type PTMode, type Settings } from "../settings";
import { getVoxelScene, height, skyColor, sunDirection, TORCHES, WATER } from "../terrain";
import { buildVoxelVolume, VOXEL_GRID, VOXEL_GRID_ORIGIN } from "./voxel-volume";
import {
  DISPLAY_FRAGMENT,
  FULLSCREEN_VERTEX,
  GBUF_FRAGMENT,
  POST_FRAGMENT,
  RAY_FRAGMENT,
  TRACE_FRAGMENT,
} from "./shaders";

const SAMPLES_PER_FRAME = 1;
// Once converged, only water scenes keep tracing; a single sample per frame keeps
// the waves moving without paying the full per-frame cost.
const SAMPLES_WHEN_CONVERGED = 1;
// With water on and the camera still, the reflection needs more samples per frame
// to lose its grain. traceShare still throttles this when frames run long.
const SAMPLES_WHEN_WATER_CONVERGED = 3;
// After the camera came to rest the warped picture is refined with this many
// fresh samples, so the view that was revealed during the move fills in. The
// sample counter is not touched by them, the picture keeps the sharpness of the
// converged one it was warped from.
const SETTLED_REFINEMENT_STEPS = 24;
// Fraction of the picture one refinement sample replaces.
const SETTLED_REFINEMENT_BLEND = 1 / 8;
// Sample count the denoiser works with while the camera moves. The picture itself
// is the converged one, but the parts the movement revealed are a single fresh
// sample, and those have to be smoothed out.
const MOVING_DENOISE_SAMPLES = 16;
// Fraction of the accumulated water colour that one frame may replace. The waves
// keep moving, but not so fast that the reflection flickers.
const WATER_MIN_BLEND = 1 / 12;
// Upper bound of samples traced in one frame, so a burst of credit cannot turn
// into a huge frame-time spike.
const MAX_TRACES_PER_FRAME = 4;
// Trace work is throttled so the frame time stays near 60 FPS. When frames run
// long, each frame earns only the fraction of a sample the budget allows.
const TARGET_FRAME_SECONDS = 1 / 60;
const MIN_TRACE_SHARE = 0.2;
const CAMERA_POSITION_EPSILON = 0.005;
const CAMERA_ROTATION_EPSILON = 0.0008;
const CAMERA_SETTLE_SECONDS = 0.18;
const SAMPLE_CLAMP = 1.5;
const MAX_PIXELS = 1920 * 1080;
const WATER_SURFACE_Y = WATER + 0.08;
const TORCH_FLAME_LIFT = 0.6;
const SUN_ANGULAR_RADIUS = 0.02;
// The water absorption coefficient is per world unit; at full strength a few units
// of depth already cut the light to ~0, which made everything seen underwater black.
const WATER_ABSORB_SCALE = 0.06;
const TORCH_COLOR = new THREE.Color(1, 0.45, 0.16);
const TORCH_POSITIONS = TORCHES.map(
  ([x, z]) => new THREE.Vector3(x, Math.max(height(x, z), WATER) + 1 + TORCH_FLAME_LIFT, z),
);
const QUAD_VERTICES = new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]);

function disablePathTracing() {
  const state = useGame.getState();
  state.setPathTracingStatus("error");
  state.set({ pathTracing: false });
}

function lightingKey(s: Settings) {
  return [
    s.time,
    s.sunIntensity,
    s.moonIntensity,
    s.ambient,
    s.weather,
    s.torches,
    s.water,
    s.waterColor,
    s.waterOpacity,
    s.ptMaxBounces,
  ].join("|");
}

// Render the accumulation at a fraction of the canvas (user quality), capped to
// Full-HD so an RTX 3050 stays smooth; keep the aspect ratio when clamping.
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
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
    depthBuffer: false,
    stencilBuffer: false,
  });
}

function createByteTarget(width: number, depth: number) {
  return new THREE.WebGLRenderTarget(width, depth, {
    type: THREE.UnsignedByteType,
    format: THREE.RGBAFormat,
    minFilter: THREE.NearestFilter,
    magFilter: THREE.NearestFilter,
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

class VoxelPathTracer {
  private readonly volume = new THREE.Data3DTexture(
    buildVoxelVolume(getVoxelScene()),
    VOXEL_GRID.x,
    VOXEL_GRID.y,
    VOXEL_GRID.z,
  );

  private readonly traceUniforms = {
    uPrev: { value: null as THREE.Texture | null },
    uVolume: { value: this.volume },
    uGridOrigin: { value: VOXEL_GRID_ORIGIN.clone() },
    uCamPos: { value: new THREE.Vector3() },
    uCamForward: { value: new THREE.Vector3() },
    uCamRight: { value: new THREE.Vector3() },
    uCamUp: { value: new THREE.Vector3() },
    uTanHalfFov: { value: 1 },
    uAspect: { value: 1 },
    uRenderSize: { value: new THREE.Vector2(1, 1) },
    uSampleIndex: { value: 0 },
    uSampleClamp: { value: SAMPLE_CLAMP },
    uBlend: { value: 1 },
    uPrevCamPos: { value: new THREE.Vector3() },
    uPrevCamForward: { value: new THREE.Vector3() },
    uPrevCamRight: { value: new THREE.Vector3() },
    uPrevCamUp: { value: new THREE.Vector3() },
    uPrevTanHalfFov: { value: 1 },
    uPrevAspect: { value: 1 },
    uReproject: { value: 0 },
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
    uWaterBlend: { value: WATER_MIN_BLEND },
    uTime: { value: 0 },
    uWaveAmp: { value: 0.05 },
    uTorchPos: { value: TORCH_POSITIONS.map((p) => p.clone()) },
    uTorchColor: { value: new THREE.Vector3() },
    uTorchEmission: { value: new THREE.Vector3() },
  };

  private readonly trace = new THREE.ShaderMaterial({
    uniforms: this.traceUniforms,
    vertexShader: FULLSCREEN_VERTEX,
    fragmentShader: TRACE_FRAGMENT,
    glslVersion: THREE.GLSL3,
    depthTest: false,
    depthWrite: false,
  });

  // The ray-traced pass: deterministic, so a single frame is already the final
  // picture (no grain, no accumulation). It shares the uniforms of the trace
  // pass, the camera and the lighting are written the same way.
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
    uSamples: { value: 0 },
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
    uResolution: { value: new THREE.Vector2(1, 1) },
    uSunScreen: { value: new THREE.Vector2(0.5, 0.5) },
    uSunVisible: { value: 0 },
    uTime: { value: 0 },
    uBloom: { value: 1 },
    uBloomIntensity: { value: 0.4 },
    uGodrays: { value: 1 },
    uFlare: { value: 1 },
    uRayLod: { value: 0 },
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
  private readonly traceScene: THREE.Scene;
  private readonly rayScene: THREE.Scene;
  private readonly gbufScene: THREE.Scene;
  private readonly displayScene: THREE.Scene;
  private readonly postScene: THREE.Scene;
  private readonly quadCamera = new THREE.Camera();
  private targets: THREE.WebGLRenderTarget[] = [];
  private gbuffer: THREE.WebGLRenderTarget | null = null;
  private sceneTarget: THREE.WebGLRenderTarget | null = null;
  private readonly sunWorld = new THREE.Vector3();
  private readonly sunView = new THREE.Vector3();
  private current = 0;
  private samples = 0;
  private maxSamples = 256;
  private bouncesEffective = -1;
  private lastReported = -1;
  private stateKey = "";
  private moving = false;
  // Which renderer is active: the stochastic path tracer (its picture needs
  // many frames to converge) or the deterministic ray tracer (every frame is
  // already the final picture).
  private mode: PTMode = "path";
  private jitterIndex = 0;
  // While the camera moves the converged picture is frozen in one of the two
  // accumulation targets and reprojected into the new view, so the moving
  // picture shows exactly the settled one instead of a noisy fresh trace.
  private frozenIndex = 0;
  // Camera basis the frozen picture was rendered from. The reprojection has to
  // use it, not the camera of the last moving frame.
  private readonly snapshotCamPos = new THREE.Vector3();
  private readonly snapshotCamForward = new THREE.Vector3();
  private readonly snapshotCamRight = new THREE.Vector3();
  private readonly snapshotCamUp = new THREE.Vector3();
  private snapshotTanHalfFov = 1;
  private snapshotAspect = 1;
  private hasSnapshot = false;
  // Fresh samples that still have to be blended into the picture that was warped
  // during the last camera movement.
  private refineSteps = 0;
  // Previous-frame camera basis for temporal reprojection of the accumulation.
  private readonly prevCamPos = new THREE.Vector3();
  private readonly prevCamForward = new THREE.Vector3();
  private readonly prevCamRight = new THREE.Vector3();
  private readonly prevCamUp = new THREE.Vector3();
  private prevTanHalfFov = 1;
  private prevAspect = 1;
  private hasPrevCam = false;
  private readonly cameraPosition = new THREE.Vector3();
  private readonly cameraQuaternion = new THREE.Quaternion();
  private readonly cameraAnchorPosition = new THREE.Vector3();
  private readonly cameraAnchorQuaternion = new THREE.Quaternion();
  private hasCameraAnchor = false;
  // The camera has not moved yet, so the view counts as settled from the start.
  private settledSeconds = CAMERA_SETTLE_SECONDS;
  private frameSecondsEma = TARGET_FRAME_SECONDS;
  private traceCredit = 0;

  constructor() {
    this.volume.format = THREE.RGBAFormat;
    this.volume.type = THREE.UnsignedByteType;
    this.volume.minFilter = THREE.NearestFilter;
    this.volume.magFilter = THREE.NearestFilter;
    this.volume.generateMipmaps = false;
    this.volume.unpackAlignment = 1;
    this.volume.needsUpdate = true;
    this.quad.setAttribute("position", new THREE.BufferAttribute(QUAD_VERTICES, 3));
    this.traceScene = createQuadScene(this.quad, this.trace);
    this.rayScene = createQuadScene(this.quad, this.ray);
    this.gbufScene = createQuadScene(this.quad, this.gbuf);
    this.displayScene = createQuadScene(this.quad, this.display);
    this.postScene = createQuadScene(this.quad, this.post);
  }

  render(
    gl: THREE.WebGLRenderer,
    camera: THREE.PerspectiveCamera,
    settings: Settings,
    delta: number,
  ): "settling" | "active" {
    const cssWidth = gl.domElement.width;
    const cssHeight = gl.domElement.height;

    this.frameSecondsEma = THREE.MathUtils.lerp(this.frameSecondsEma, delta, 0.1);

    camera.updateMatrixWorld();
    camera.getWorldPosition(this.cameraPosition);
    camera.getWorldQuaternion(this.cameraQuaternion);

    if (!this.hasCameraAnchor) {
      this.cameraAnchorPosition.copy(this.cameraPosition);
      this.cameraAnchorQuaternion.copy(this.cameraQuaternion);
      this.hasCameraAnchor = true;
    }

    const cameraMoved =
      this.cameraPosition.distanceToSquared(this.cameraAnchorPosition) >
        CAMERA_POSITION_EPSILON ** 2 ||
      this.cameraQuaternion.angleTo(this.cameraAnchorQuaternion) > CAMERA_ROTATION_EPSILON;

    if (cameraMoved) {
      this.cameraAnchorPosition.copy(this.cameraPosition);
      this.cameraAnchorQuaternion.copy(this.cameraQuaternion);
      this.settledSeconds = 0;
    } else {
      this.settledSeconds += delta;
    }

    const key = lightingKey(settings);
    if (key !== this.stateKey) {
      this.stateKey = key;
      this.cameraAnchorPosition.copy(this.cameraPosition);
      this.cameraAnchorQuaternion.copy(this.cameraQuaternion);
      this.reset();
    }

    // Constant render size while path tracing: the accumulation buffers must not
    // be reallocated mid-session, otherwise their converged content is dropped
    // and the next frames fall back to a single noisy sample.
    const { width, height: depth } = computeRenderSize(
      cssWidth,
      cssHeight,
      settings.ptResolutionScale,
    );
    this.ensureTargets(width, depth);

    this.maxSamples = settings.ptMaxSamples;
    const bounces = settings.ptMaxBounces;
    this.bouncesEffective = bounces;

    if (settings.ptMode !== this.mode) {
      this.mode = settings.ptMode;
      // The picture of the other mode cannot be reused.
      this.moving = false;
      this.hasSnapshot = false;
      this.refineSteps = 0;
      this.settledSeconds = CAMERA_SETTLE_SECONDS;
      this.samples = 0;
      this.reportSamples(true);
    }

    if (this.mode === "ray") {
      // The ray-traced picture is deterministic, so every frame is the final
      // one: nothing has to be accumulated, warped or refined, and the picture
      // while the camera moves is exactly the picture at rest.
      this.writeUniforms(camera, settings, width, depth, bounces);
      this.renderGuide(gl);
      this.renderRayFrame(gl);
      this.present(gl, camera, settings);
      const state = useGame.getState();
      if (state.pathTracingStatus !== "active") state.setPathTracingStatus("active");
      return "active";
    }

    // While the camera moves the converged picture is warped into the new view,
    // so the picture on screen stays the settled one instead of a noisy fresh
    // trace that lags behind the camera.
    const moving = this.settledSeconds < CAMERA_SETTLE_SECONDS;
    if (moving !== this.moving) {
      this.moving = moving;
      if (moving) {
        // Freeze the converged picture: it is the source of the reprojection for
        // the whole movement, so it must not be overwritten.
        this.frozenIndex = this.current;
        this.captureSnapshotCamera();
      } else {
        // The camera came to rest. The warped picture that is on screen belongs to
        // the new view, so it stays on screen and is refined with fresh samples
        // instead of dropping back to a single noisy sample.
        this.frozenIndex = this.current;
        this.refineSteps = SETTLED_REFINEMENT_STEPS;
        // Trace a fresh sample right away instead of waiting for the throttle
        // to earn one.
        this.traceCredit = 1;
      }
    }

    if (moving) {
      const state = useGame.getState();
      if (state.pathTracingStatus !== "settling") state.setPathTracingStatus("settling");
    } else {
      const state = useGame.getState();
      if (state.pathTracingStatus !== "active") state.setPathTracingStatus("active");
    }

    this.writeUniforms(camera, settings, width, depth, bounces);
    if (moving) this.applySnapshotCamera();
    this.renderGuide(gl);

    if (moving) {
      if (this.hasSnapshot) {
        // The picture on screen is the frozen one, warped into the new view. The
        // trace only supplies the depth that the reprojection needs, the colour
        // stays the converged one. Same cost as the settled state, so moving
        // stays smooth.
        this.traceSample(gl, 0, 0, true, false, true);
      } else {
        // Nothing usable to warp (the lighting changed under the moving camera),
        // so show a fresh sample until the view converges again.
        this.traceSample(gl, 1, 0, false, false);
      }
      this.present(gl, camera, settings);
      return "settling";
    }

    const converged = this.samples >= this.maxSamples;
    const samplesWanted = converged
      ? settings.water
        ? SAMPLES_WHEN_WATER_CONVERGED
        : SAMPLES_WHEN_CONVERGED
      : SAMPLES_PER_FRAME;
    this.traceCredit += samplesWanted * this.traceShare();
    // The picture that was warped during the movement still misses what the move
    // revealed, so it is refined with fresh samples first.
    const refining = this.refineSteps > 0;
    // Water keeps tracing after the image converges: its waves move every frame, so
    // a frozen accumulation would show a still, blurred reflection.
    const canTrace = refining || this.samples < this.maxSamples || settings.water;
    const remaining = refining
      ? Infinity
      : this.samples < this.maxSamples ? this.maxSamples - this.samples : Infinity;
    const planned = canTrace
      ? Math.min(
          Math.max(Math.floor(this.traceCredit), refining ? 1 : 0),
          remaining,
          MAX_TRACES_PER_FRAME,
        )
      : 0;
    // Several samples traced in one frame must not multiply the per-frame update
    // rate: scale the blend so the frame still replaces the same fraction of the
    // water colour while the samples of that frame average each other. Without
    // this the effective blend grows with the sample count and the water gets
    // noisier, not cleaner.
    const waterBlend =
      planned > 1 ? 1 - Math.pow(1 - WATER_MIN_BLEND, 1 / planned) : WATER_MIN_BLEND;
    for (let i = 0; i < planned; i++) {
      // A refinement sample replaces a fixed fraction of the warped picture and is
      // not counted, so the picture keeps the sharpness of the converged one.
      const blend = refining ? SETTLED_REFINEMENT_BLEND : 1 / (this.samples + 1);
      this.traceSample(gl, blend, waterBlend, false, !refining);
      if (refining) this.refineSteps -= 1;
      this.traceCredit -= 1;
    }
    this.traceCredit = Math.min(this.traceCredit, 1);

    this.present(gl, camera, settings);
    return "active";
  }

  private traceShare() {
    return THREE.MathUtils.clamp(TARGET_FRAME_SECONDS / this.frameSecondsEma, MIN_TRACE_SHARE, 1);
  }

  private reset() {
    // The frozen picture was traced with the old lighting, it cannot be reused.
    this.hasSnapshot = false;
    this.refineSteps = 0;
    this.clearSamples(true);
  }

  private clearSamples(force = false) {
    if (this.samples === 0) {
      if (force) this.reportSamples(true);
      return;
    }
    this.samples = 0;
    this.reportSamples(true);
  }

  dispose() {
    this.volume.dispose();
    this.trace.dispose();
    this.ray.dispose();
    this.gbuf.dispose();
    this.display.dispose();
    this.post.dispose();
    this.quad.dispose();
    this.targets.forEach((target) => target.dispose());
    this.targets = [];
    this.gbuffer?.dispose();
    this.gbuffer = null;
    this.sceneTarget?.dispose();
    this.sceneTarget = null;
  }

  private ensureTargets(width: number, depth: number) {
    const [first] = this.targets;
    if (first && first.width === width && first.height === depth && this.gbuffer) return;
    this.targets.forEach((target) => target.dispose());
    this.targets = [createFloatTarget(width, depth), createFloatTarget(width, depth)];
    this.gbuffer?.dispose();
    this.gbuffer = createByteTarget(width, depth);
    this.current = 0;
    this.samples = 0;
    this.bouncesEffective = -1;
    // New buffers hold garbage; drop the reprojection history until next frame.
    this.hasPrevCam = false;
    this.hasSnapshot = false;
    this.refineSteps = 0;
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

    // Reproject against the previous frame's camera. uReproject itself is toggled
    // per-sample in traceSample (only the first sample of a frame reprojects the
    // real history buffer); here we just publish the previous camera basis.
    if (this.hasPrevCam) {
      u.uPrevCamPos.value.copy(this.prevCamPos);
      u.uPrevCamForward.value.copy(this.prevCamForward);
      u.uPrevCamRight.value.copy(this.prevCamRight);
      u.uPrevCamUp.value.copy(this.prevCamUp);
      u.uPrevTanHalfFov.value = this.prevTanHalfFov;
      u.uPrevAspect.value = this.prevAspect;
    } else {
      u.uPrevCamPos.value.copy(camPos);
      u.uPrevCamForward.value.copy(camForward);
      u.uPrevCamRight.value.copy(camRight);
      u.uPrevCamUp.value.copy(camUp);
      u.uPrevTanHalfFov.value = tanHalfFov;
      u.uPrevAspect.value = aspect;
    }
    this.prevCamPos.copy(camPos);
    this.prevCamForward.copy(camForward);
    this.prevCamRight.copy(camRight);
    this.prevCamUp.copy(camUp);
    this.prevTanHalfFov = tanHalfFov;
    this.prevAspect = aspect;
    this.hasPrevCam = true;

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
    setVec3(u.uSkyHorizon.value, sky, s.ambient);
    setVec3(u.uSkyZenith.value, zenith, s.ambient);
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

    u.uTime.value = performance.now() * 0.001;
    u.uWaveAmp.value = s.water ? THREE.MathUtils.clamp(0.03 + s.waveIntensity * 0.1, 0, 0.26) : 0;

    const nightFactor = 1 - THREE.MathUtils.smoothstep(sunDir.y, -0.1, 0.15);
    const torchOn = s.torches ? 1 : 0;
    // Keep the glow blocks lit even at sunset (not only at night) so their warm
    // red light bleeds onto the terrain and trees through the path tracer.
    const torchGlow = torchOn * (0.6 + 1.6 * nightFactor);
    setVec3(u.uTorchColor.value, TORCH_COLOR, torchGlow);
    u.uTorchEmission.value.set(1, 0.42, 0.16).multiplyScalar(torchGlow * 5.0);
  }

  private renderGuide(gl: THREE.WebGLRenderer) {
    if (!this.gbuffer) return;
    gl.setRenderTarget(this.gbuffer);
    gl.render(this.gbufScene, this.quadCamera);
  }

  // One deterministic ray-traced frame. It replaces the accumulation completely,
  // so the picture is finished right away and the sample count is full.
  private renderRayFrame(gl: THREE.WebGLRenderer) {
    const write = this.targets[1 - this.current]!;
    gl.setRenderTarget(write);
    gl.render(this.rayScene, this.quadCamera);
    this.current = 1 - this.current;
    this.samples = this.maxSamples;
    this.reportSamples(true);
  }

  private traceSample(
    gl: THREE.WebGLRenderer,
    blend: number,
    waterBlend: number,
    reproject = false,
    count = true,
    frozen = false,
  ) {
    const readIndex = frozen ? this.frozenIndex : this.current;
    const read = this.targets[readIndex]!;
    const write = this.targets[1 - readIndex]!;
    this.traceUniforms.uPrev.value = read.texture;
    this.traceUniforms.uSampleIndex.value = this.jitterIndex++;
    this.traceUniforms.uBlend.value = blend;
    this.traceUniforms.uWaterBlend.value = waterBlend;
    this.traceUniforms.uReproject.value = reproject ? 1 : 0;
    gl.setRenderTarget(write);
    gl.render(this.traceScene, this.quadCamera);
    this.current = 1 - readIndex;
    // A warped frame is not a new sample of the scene, so it does not count
    // towards the convergence.
    if (count) {
      this.samples += 1;
      this.reportSamples(false);
    }
  }

  // The frozen picture was rendered by the previous frame, so its camera basis
  // is the one the reprojection has to use. A picture that was traced with a
  // different lighting is not usable, that is why the sample count is checked.
  private captureSnapshotCamera() {
    if (!this.hasPrevCam || this.samples === 0) {
      this.hasSnapshot = false;
      return;
    }
    this.snapshotCamPos.copy(this.prevCamPos);
    this.snapshotCamForward.copy(this.prevCamForward);
    this.snapshotCamRight.copy(this.prevCamRight);
    this.snapshotCamUp.copy(this.prevCamUp);
    this.snapshotTanHalfFov = this.prevTanHalfFov;
    this.snapshotAspect = this.prevAspect;
    this.hasSnapshot = true;
  }

  private applySnapshotCamera() {
    if (!this.hasSnapshot) return;
    const u = this.traceUniforms;
    u.uPrevCamPos.value.copy(this.snapshotCamPos);
    u.uPrevCamForward.value.copy(this.snapshotCamForward);
    u.uPrevCamRight.value.copy(this.snapshotCamRight);
    u.uPrevCamUp.value.copy(this.snapshotCamUp);
    u.uPrevTanHalfFov.value = this.snapshotTanHalfFov;
    u.uPrevAspect.value = this.snapshotAspect;
  }

  private reportSamples(force: boolean) {
    const next = this.samples;
    if (force || next === 0 || next >= this.maxSamples || next - this.lastReported >= 8) {
      this.lastReported = next;
      usePTStats.getState().setSamples(next);
    }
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
    const source = this.targets[this.current]!;
    this.displayUniforms.uAccum.value = source.texture;
    this.displayUniforms.uGBuffer.value = this.gbuffer?.texture ?? null;
    this.displayUniforms.uAccumSize.value.set(source.width, source.height);
    // While the camera moves the picture is the converged one, but the parts the
    // movement revealed are a single fresh sample. The denoiser works with a
    // lower sample count then, so those get smoothed without touching the rest.
    // The ray-traced picture is finished in every frame, so the denoiser always
    // works in its tight setting there.
    this.displayUniforms.uSamples.value =
      this.mode === "ray"
        ? this.maxSamples
        : this.moving || this.refineSteps > 0
          ? Math.min(this.samples, MOVING_DENOISE_SAMPLES)
          : this.samples;
    this.displayUniforms.uExposure.value = s.exposure;
    this.displayUniforms.uDenoise.value = s.ptDenoiser ? 1 : 0;

    const cssWidth = gl.domElement.width;
    const cssHeight = gl.domElement.height;
    this.ensureSceneTarget(cssWidth, cssHeight);

    // Render the tonemapped PT result into an offscreen buffer so the post pass
    // can read it for bloom / god rays / lens flare.
    gl.setRenderTarget(this.sceneTarget);
    gl.render(this.displayScene, this.quadCamera);

    this.applyPostUniforms(camera, s, this.sceneTarget!.texture, cssWidth, cssHeight, 2.0);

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
    rayLod: number,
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
    pu.uResolution.value.set(cssWidth, cssHeight);
    pu.uSunScreen.value.set(this.sunWorld.x * 0.5 + 0.5, this.sunWorld.y * 0.5 + 0.5);
    pu.uSunVisible.value = inFront && sunDir.y > -0.05 ? 1 : 0;
    pu.uTime.value = performance.now() * 0.001;
    pu.uBloom.value = s.bloom ? 1 : 0;
    pu.uBloomIntensity.value = s.bloomIntensity;
    // God rays + lens flare stay on while moving too (the accumulation is now
    // NaN/hot sanitised so the bright-pass no longer turns stray samples into
    // streaky specks). Only hidden when the sun is behind the camera.
    pu.uGodrays.value = s.godrays ? 1 : 0;
    pu.uFlare.value = s.godrays ? 1 : 0;
    pu.uRayLod.value = rayLod;
  }
}

export function PathTracer() {
  const { gl, scene, camera } = useThree();
  const tracerRef = useRef<VoxelPathTracer | null>(null);

  useEffect(() => {
    const context = gl.getContext();
    const supportsFloatTargets =
      context instanceof WebGL2RenderingContext &&
      context.getExtension("EXT_color_buffer_float") !== null;
    if (!supportsFloatTargets) {
      disablePathTracing();
      return;
    }

    let tracer: VoxelPathTracer;
    try {
      tracer = new VoxelPathTracer();
    } catch (error) {
      console.error(
        "Path tracer failed to initialize; falling back to rasterized rendering.",
        error,
      );
      disablePathTracing();
      return;
    }
    tracerRef.current = tracer;
    usePTStats.getState().setSamples(0);
    useGame.getState().setPathTracingStatus("active");
    return () => {
      tracerRef.current = null;
      tracer.dispose();
      usePTStats.getState().setSamples(0);
    };
  }, [gl]);

  useFrame((_, delta) => {
    const tracer = tracerRef.current;
    if (!tracer) {
      gl.render(scene, camera);
      return;
    }
    try {
      tracer.render(
        gl,
        camera as THREE.PerspectiveCamera,
        useGame.getState(),
        Math.min(delta, 0.05),
      );
    } catch (error) {
      console.error("Path tracer failed; falling back to rasterized rendering.", error);
      disablePathTracing();
    }
  }, 1);

  return null;
}
