import { useEffect } from "react";
import { useThree } from "@react-three/fiber";

// The canvas renders on demand, so this is the only thing that decides how often a
// frame is produced. Capped at 60: the ray tracer is the expensive pass, and letting it
// run at the display's refresh rate above that buys nothing visible while it pins the
// GPU and spins the fan.
export function FpsLock() {
  const { invalidate } = useThree();

  useEffect(() => {
    let handle = 0;
    let lastTime = performance.now();
    const targetFrameTime = 1000 / 60;

    const loop = (now: number) => {
      handle = requestAnimationFrame(loop);
      const elapsed = now - lastTime;
      // Half a millisecond of slack, because a 60 Hz display delivers its timestamps at
      // 16.6(6) ms and they land either side of the target. A strict comparison then
      // rejects a frame that was a fraction of a microsecond early, the accumulator
      // carries the debt forward, and the loop settles at 30 FPS.
      if (elapsed >= targetFrameTime - 0.5) {
        lastTime = now - (elapsed % targetFrameTime);
        invalidate();
      }
    };

    handle = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(handle);
  }, [invalidate]);

  return null;
}
