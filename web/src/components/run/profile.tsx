"use client";

import { useMemo, useState } from "react";

import { loss as formatLoss, percent } from "@/lib/format";
import { ticks } from "@/lib/map";
import type { Epoch } from "@/lib/types";
import { cn } from "@/lib/utils";

type Measure = "loss" | "accuracy" | "rate" | "gradient";

const MEASURES: Record<
  Measure,
  {
    label: string;
    lines: { key: keyof Epoch; name: string; color: string }[];
    show: (v: number) => string;
  }
> = {
  loss: {
    label: "Loss",
    lines: [
      { key: "train_loss", name: "Training images", color: "var(--wood)" },
      { key: "val_loss", name: "Validation images", color: "var(--river)" },
    ],
    show: formatLoss,
  },
  accuracy: {
    label: "Accuracy",
    lines: [
      { key: "train_accuracy", name: "Training images", color: "var(--wood)" },
      { key: "val_accuracy", name: "Validation images", color: "var(--river)" },
    ],
    show: (v) => percent(v, 1),
  },
  rate: {
    label: "Rate",
    lines: [{ key: "learning_rate", name: "Learning rate", color: "var(--ridge)" }],
    show: (v) => String(Number(v.toPrecision(2))),
  },
  gradient: {
    label: "Gradient",
    lines: [{ key: "grad_norm", name: "Length before clipping", color: "var(--ridge)" }],
    show: formatLoss,
  },
};

/** One value per epoch, like the height profile of a walk. Pointing at it chooses the epoch. */
export function Profile({
  epochs,
  total,
  epoch,
  best,
  onEpoch,
}: {
  epochs: Epoch[];
  /** How many epochs the axis has room for. While training, that is more than there are. */
  total?: number;
  epoch?: number;
  best?: number;
  onEpoch?: (epoch: number) => void;
}) {
  const [measure, setMeasure] = useState<Measure>("loss");
  const { lines, show } = MEASURES[measure];
  const last = Math.max(total ?? epochs.length, 2);
  const scale = useMemo(() => {
    const all = epochs.flatMap((e) => lines.map((l) => e[l.key]));
    const low = measure === "accuracy" ? Math.min(...all) : 0;
    const high = Math.max(...all);
    const room = (high - low || Math.abs(high) || 1) * 0.06;
    return { low: measure === "accuracy" ? low - room : 0, high: high + room };
  }, [epochs, lines, measure]);
  const left = (e: number) => ((e - 1) / (last - 1)) * 100;
  const top = (v: number) => 100 - ((v - scale.low) / (scale.high - scale.low)) * 100;
  const chosen = epoch ? epochs[epoch - 1] : epochs.at(-1);

  return (
    <div>
      <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2">
        <div className="bg-muted flex rounded-md p-0.5" role="group" aria-label="What to show">
          {(Object.keys(MEASURES) as Measure[]).map((m) => (
            <button
              key={m}
              type="button"
              aria-pressed={m === measure}
              onClick={() => setMeasure(m)}
              className={cn(
                "focus-visible:ring-ring/50 h-9 rounded-sm px-2.5 text-sm font-medium outline-none focus-visible:ring-3 sm:px-3",
                m === measure ? "bg-card shadow-xs" : "text-muted-foreground hover:text-foreground",
              )}
            >
              {MEASURES[m].label}
            </button>
          ))}
        </div>
        <p className="figures flex flex-wrap gap-x-4 text-sm">
          {lines.map((l) => (
            <span key={l.key} className="inline-flex items-center gap-1.5">
              <span className="h-0.5 w-4" style={{ background: l.color }} aria-hidden />
              {l.name}
              <span className="min-w-12 font-semibold">{chosen && show(chosen[l.key])}</span>
            </span>
          ))}
        </p>
      </div>
      <div className="figures text-muted-foreground mt-3 grid grid-cols-[3rem_1fr] text-xs">
        <div className="relative h-44">
          {ticks(scale.low, scale.high).map((t) => (
            <span
              key={t}
              className="absolute right-2 -translate-y-1/2"
              style={{ top: `${top(t)}%` }}
            >
              {measure === "accuracy" ? `${Number((100 * t).toFixed(2))}%` : t}
            </span>
          ))}
        </div>
        <div
          className="relative h-44 touch-pan-y"
          onPointerMove={(event) => {
            if (!onEpoch) return;
            const box = event.currentTarget.getBoundingClientRect();
            const at = Math.round(((event.clientX - box.left) / box.width) * (last - 1)) + 1;
            onEpoch(Math.min(Math.max(at, 1), epochs.length));
          }}
        >
          <svg
            viewBox="0 0 100 100"
            preserveAspectRatio="none"
            className="absolute inset-0 size-full overflow-visible"
            aria-hidden
          >
            {ticks(scale.low, scale.high).map((t) => (
              <line
                key={t}
                x1={0}
                x2={100}
                y1={top(t)}
                y2={top(t)}
                stroke="var(--border)"
                vectorEffect="non-scaling-stroke"
              />
            ))}
            {lines.length > 1 && epochs.length > 1 && (
              <polygon
                points={[
                  ...epochs.map((e) => `${left(e.epoch)},${top(e[lines[1].key])}`),
                  `${left(epochs.length)},100`,
                  "0,100",
                ].join(" ")}
                fill="var(--river)"
                opacity={0.1}
              />
            )}
            {lines.map((l) => (
              <polyline
                key={l.key}
                points={epochs.map((e) => `${left(e.epoch)},${top(e[l.key])}`).join(" ")}
                fill="none"
                stroke={l.color}
                strokeWidth={2}
                strokeLinejoin="round"
                vectorEffect="non-scaling-stroke"
              />
            ))}
          </svg>
          {best !== undefined && (
            <span
              className="border-trail text-trail pointer-events-none absolute inset-y-0 border-l border-dashed"
              style={{ left: `${left(best)}%` }}
            >
              <span
                className={cn(
                  "absolute top-0 whitespace-nowrap font-semibold",
                  best > last * 0.75 ? "right-1.5" : "left-1.5",
                )}
              >
                Best, epoch {best}
              </span>
            </span>
          )}
          {epoch !== undefined && epoch > 0 && (
            <span
              className="bg-foreground/60 pointer-events-none absolute inset-y-0 w-px"
              style={{ left: `${left(epoch)}%` }}
            />
          )}
          {(epoch === undefined
            ? epochs.slice(-1)
            : epochs.slice(Math.max(epoch - 1, 0), epoch)
          ).flatMap((e) =>
            lines.map((l) => (
              <span
                key={l.key}
                className="border-card pointer-events-none absolute size-3 -translate-1/2 rounded-full border-2"
                style={{ left: `${left(e.epoch)}%`, top: `${top(e[l.key])}%`, background: l.color }}
              />
            )),
          )}
        </div>
        <div className="relative col-start-2 mt-1.5 h-4">
          {ticks(1, last, 6)
            .filter(Number.isInteger)
            .map((t) => (
              <span key={t} className="absolute -translate-x-1/2" style={{ left: `${left(t)}%` }}>
                {t}
              </span>
            ))}
        </div>
        <p className="col-start-2 text-center">Epoch</p>
      </div>
    </div>
  );
}
