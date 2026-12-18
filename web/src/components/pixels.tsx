"use client";

import { useEffect, useRef } from "react";

import { cn } from "@/lib/utils";

/** A 28 x 28 image. `paint` gives the colour of pixel i as [r, g, b, alpha]. */
export function Pixels({
  paint,
  label,
  className,
}: {
  paint: (i: number) => [number, number, number, number];
  label: string;
  className?: string;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const context = canvas.current?.getContext("2d");
    if (!context) return;
    const image = context.createImageData(28, 28);
    for (let i = 0; i < 784; i++) image.data.set(paint(i), 4 * i);
    context.putImageData(image, 0, 0);
  }, [paint]);
  return (
    <canvas
      ref={canvas}
      width={28}
      height={28}
      role="img"
      aria-label={label}
      className={cn("aspect-square w-full [image-rendering:pixelated]", className)}
    />
  );
}
