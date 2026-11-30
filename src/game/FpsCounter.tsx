import { useRef, type RefObject } from "react";
import { useFrame } from "@react-three/fiber";

type FpsCounterProps = {
  displayRef: RefObject<HTMLSpanElement | null>;
};

export function FpsCounter({ displayRef }: FpsCounterProps) {
  const frameCount = useRef(0);
  const elapsedTime = useRef(0);

  useFrame((_, delta) => {
    frameCount.current += 1;
    elapsedTime.current += Math.min(delta, 0.1);

    if (elapsedTime.current < 0.5) return;

    if (displayRef.current) {
      displayRef.current.textContent = `${Math.round(frameCount.current / elapsedTime.current)}`;
    }

    frameCount.current = 0;
    elapsedTime.current = 0;
  });

  return null;
}
