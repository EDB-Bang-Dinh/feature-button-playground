import { useEffect, useRef } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";
import type { WebGLPathTracer } from "three-gpu-pathtracer";
import type { GenerateMeshBVHWorker } from "three-mesh-bvh/worker";
import { useGame, type Settings } from "./settings";

function lightingSignature(settings: Settings) {
  return [
    settings.time,
    settings.sunIntensity,
    settings.moonIntensity,
    settings.ambient,
    settings.exposure,
    settings.waterColor,
    settings.waterOpacity,
    settings.reflection,
  ].join("|");
}

export function PathTracingController() {
  const { gl, scene, camera } = useThree();
  const tracerRef = useRef<WebGLPathTracer | null>(null);
  const readyRef = useRef(false);
  const buildStartedRef = useRef(false);
  const cancelledRef = useRef(false);
  const cameraMatrixRef = useRef(new THREE.Matrix4());
  const lightingSignatureRef = useRef("");

  useEffect(() => {
    const renderer = gl as THREE.WebGLRenderer;
    let disposed = false;
    let tracer: WebGLPathTracer | null = null;
    let worker: GenerateMeshBVHWorker | null = null;

    cancelledRef.current = false;
    readyRef.current = false;
    buildStartedRef.current = false;
    tracerRef.current = null;

    if (!renderer.capabilities.isWebGL2) {
      useGame.getState().setPathTracingStatus("error");
      useGame.getState().set({ pathTracing: false });
    } else {
      useGame.getState().setPathTracingStatus("building");
      void Promise.all([import("three-gpu-pathtracer"), import("three-mesh-bvh/worker")])
        .then(([pathTracerModule, bvhModule]) => {
          if (disposed) return;
          try {
            tracer = new pathTracerModule.WebGLPathTracer(renderer);
            worker = new bvhModule.GenerateMeshBVHWorker();
            tracer.setBVHWorker(worker);
            tracer.bounces = 5;
            tracer.transmissiveBounces = 2;
            tracer.filterGlossyFactor = 1.15;
            tracer.dynamicLowRes = true;
            tracer.lowResScale = 0.18;
            tracer.renderDelay = 80;
            tracer.minSamples = 3;
            tracer.fadeDuration = 360;
            tracer.synchronizeRenderSize = true;
            tracer.rasterizeScene = true;
            tracerRef.current = tracer;
          } catch {
            tracer?.dispose();
            worker?.dispose();
            if (disposed) return;
            useGame.getState().setPathTracingStatus("error");
            useGame.getState().set({ pathTracing: false });
          }
        })
        .catch(() => {
          if (disposed) return;
          useGame.getState().setPathTracingStatus("error");
          useGame.getState().set({ pathTracing: false });
        });
    }

    return () => {
      disposed = true;
      cancelledRef.current = true;
      readyRef.current = false;
      buildStartedRef.current = false;
      tracerRef.current = null;
      tracer?.dispose();
      worker?.dispose();
    };
  }, [gl]);

  useFrame(() => {
    const tracer = tracerRef.current;
    const renderer = gl as THREE.WebGLRenderer;

    if (!tracer) {
      renderer.render(scene, camera);
      return;
    }

    if (!buildStartedRef.current) {
      buildStartedRef.current = true;
      lightingSignatureRef.current = lightingSignature(useGame.getState());
      void tracer
        .setSceneAsync(scene, camera)
        .then(() => {
          if (cancelledRef.current) return;
          camera.updateMatrixWorld();
          cameraMatrixRef.current.copy(camera.matrixWorld);
          readyRef.current = true;
          useGame.getState().setPathTracingStatus("active");
        })
        .catch(() => {
          if (cancelledRef.current) return;
          useGame.getState().setPathTracingStatus("error");
          useGame.getState().set({ pathTracing: false });
        });
    }

    if (!readyRef.current) {
      renderer.render(scene, camera);
      return;
    }

    camera.updateMatrixWorld();
    if (!cameraMatrixRef.current.equals(camera.matrixWorld)) {
      tracer.updateCamera();
      cameraMatrixRef.current.copy(camera.matrixWorld);
    }

    const nextLightingSignature = lightingSignature(useGame.getState());
    if (nextLightingSignature !== lightingSignatureRef.current) {
      tracer.updateLights();
      tracer.updateMaterials();
      tracer.updateEnvironment();
      lightingSignatureRef.current = nextLightingSignature;
    }

    tracer.renderSample();
  }, 1);

  return null;
}
