import { useThree } from "@react-three/fiber";
import { useEffect } from "react";

const TARGET_FPS = 60;
const FRAME_INTERVAL_MS = 1000 / TARGET_FPS;
// Browsers report rAF timestamps that can land a fraction of a millisecond short of the interval.
const TIMING_TOLERANCE_MS = 1;

export function FrameRateLimiter() {
  const advance = useThree((state) => state.advance);

  useEffect(() => {
    let frameId = 0;
    let lastFrameTime = -Infinity;

    const tick = (now: number) => {
      frameId = requestAnimationFrame(tick);
      if (now - lastFrameTime < FRAME_INTERVAL_MS - TIMING_TOLERANCE_MS) return;
      lastFrameTime = now;
      advance(now);
    };

    frameId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frameId);
  }, [advance]);

  return null;
}
