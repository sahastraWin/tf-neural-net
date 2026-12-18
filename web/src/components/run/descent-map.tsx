"use client";

import { contours } from "d3-contour";
import { useMemo } from "react";

import { loss } from "@/lib/format";
import { labelSpot, levels, place, ringPath } from "@/lib/map";
import type { Landscape } from "@/lib/types";

const W = 900;
const H = 560;
const TINTS = 6;

/** Colours between two neighbouring tints, mixed by the browser so that they follow the theme. */
function tint(share: number): string {
  const at = share * (TINTS - 1);
  const low = Math.min(Math.floor(at), TINTS - 2);
  return `color-mix(in oklab, var(--h${low + 1}) ${Math.round(100 * (at - low))}%, var(--h${low}))`;
}

/** What the colours of the map mean, from the lowest loss to the highest. */
export function LossScale({ losses }: { losses: number[][] }) {
  const all = losses.flat().filter(Number.isFinite);
  return (
    <p className="figures text-muted-foreground flex items-center gap-2 text-xs">
      <span>Loss {loss(Math.min(...all))}</span>
      <span className="flex h-2.5 w-28 overflow-hidden rounded-[2px]" aria-hidden>
        {Array.from({ length: TINTS }, (_, i) => (
          <span key={i} className="flex-1" style={{ background: `var(--h${i})` }} />
        ))}
      </span>
      <span>{loss(Math.max(...all))}</span>
    </p>
  );
}

/** The loss around the path that training took, drawn like a map with contour lines. */
export function DescentMap({
  landscape,
  epoch,
  best,
}: {
  landscape: Landscape;
  epoch: number;
  best: number;
}) {
  const { xs, ys, losses, path } = landscape;
  const spots = useMemo(
    () => path.map(([x, y]) => [place(x, xs, W), H - place(y, ys, H)] as const),
    [path, xs, ys],
  );
  const heights = useMemo(() => {
    const n = xs.length;
    // Points all along the trail, since the steps between early epochs are long.
    const trail = spots.flatMap(([x, y], i) => {
      const [toX, toY] = spots[i + 1] ?? [x, y];
      return [0, 0.25, 0.5, 0.75].map((t) => [x + t * (toX - x), y + t * (toY - y)] as const);
    });
    const steps = levels(losses);
    return contours()
      .size([n, n])
      .thresholds(steps)(losses.flat())
      .map((c, i) => ({
        value: c.value,
        fill: tint(i / (steps.length - 1)),
        d: ringPath(c.coordinates, n, W, H),
        label: i > 0 && i % 2 === 0 ? labelSpot(c.coordinates, n, W, H, trail) : null,
      }));
  }, [xs, losses, spots]);

  const [x, y] = spots[epoch];
  const line = (points: typeof spots) => points.map((p) => p.join(",")).join(" ");
  const [startX, startY] = spots[0];
  const [bestX, bestY] = spots[best];
  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="block w-full rounded-md"
      role="img"
      aria-label={`Map of the validation loss. Training starts high and reaches its lowest point in epoch ${best}.`}
    >
      <rect width={W} height={H} fill="var(--h0)" />
      {heights.map((h) => (
        <path
          key={h.value}
          d={h.d}
          fill={h.fill}
          stroke="var(--ridge)"
          strokeWidth={0.9}
          strokeOpacity={0.75}
        />
      ))}
      {heights.map(
        (h) =>
          h.label && (
            <text
              key={h.value}
              x={h.label[0]}
              y={h.label[1]}
              dy="0.35em"
              textAnchor="middle"
              className="text-[15px] font-medium"
              fill="var(--ridge)"
              stroke={h.fill}
              strokeWidth={5}
              paintOrder="stroke"
            >
              {Number(h.value.toPrecision(2))}
            </text>
          ),
      )}
      <g fill="none" strokeLinejoin="round" strokeLinecap="round">
        <polyline points={line(spots)} stroke="var(--card)" strokeWidth={8} strokeOpacity={0.75} />
        <polyline
          points={line(spots)}
          stroke="var(--trail)"
          strokeWidth={2.5}
          strokeDasharray="1 7"
        />
        <polyline points={line(spots.slice(0, epoch + 1))} stroke="var(--trail)" strokeWidth={4} />
      </g>
      {spots.slice(1).map(([px, py], i) => (
        <circle
          key={i}
          cx={px}
          cy={py}
          r={3.2}
          fill="var(--trail)"
          opacity={i < epoch ? 1 : 0.45}
        />
      ))}
      <rect x={startX - 6} y={startY - 6} width={12} height={12} fill="var(--trail)" />
      <text
        x={startX}
        y={startY > H - 40 ? startY - 16 : startY + 26}
        textAnchor="middle"
        className="text-[17px] font-bold"
        fill="var(--trail)"
        stroke="var(--card)"
        strokeWidth={5}
        paintOrder="stroke"
      >
        Start
      </text>
      <g stroke="var(--card)" strokeWidth={1.5} strokeLinejoin="round">
        <path d={`M${bestX - 1.5},${bestY}v-44h3v44Z`} fill="var(--foreground)" />
        <path d={`M${bestX + 1.5},${bestY - 44}l24,8l-24,8Z`} fill="var(--trail)" />
      </g>
      <circle
        r={11}
        fill="var(--trail)"
        stroke="var(--card)"
        strokeWidth={4}
        className="transition-transform duration-200 ease-out"
        style={{ transform: `translate(${x}px, ${y}px)` }}
      />
    </svg>
  );
}
