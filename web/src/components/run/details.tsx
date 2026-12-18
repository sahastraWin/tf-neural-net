"use client";

import { useCallback } from "react";

import { Pixels } from "@/components/pixels";
import { count, percent } from "@/lib/format";
import { bytes } from "@/lib/map";
import type { Layer, Mistake, Run } from "@/lib/types";

export function Results({ run }: { run: Run }) {
  const size = run.labels.length;
  return (
    <div className="grid gap-10 lg:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
      <section className="min-w-0">
        <h3 className="font-semibold">What was read as what</h3>
        <p className="text-muted-foreground mt-1">
          Each row is a true class. The numbers are test images, and the colour is their share of
          the row.
        </p>
        <div className="mt-4 overflow-x-auto">
          <table className="figures w-full min-w-[34rem] table-fixed border-separate border-spacing-0.5 text-center text-xs">
            <thead>
              <tr>
                <th className="w-20 text-left font-medium">True</th>
                {run.labels.map((l) => (
                  <th
                    key={l}
                    className="text-muted-foreground pb-1 align-bottom font-medium break-words hyphens-auto"
                  >
                    {l}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {run.confusion.map((row, i) => {
                const all = row.reduce((a, b) => a + b, 0);
                return (
                  <tr key={run.labels[i]}>
                    <th className="pr-2 text-left font-medium">{run.labels[i]}</th>
                    {row.map((n, j) => {
                      const share = all ? n / all : 0;
                      // Mistakes are rare, so their colour grows faster than their number.
                      const strength = i === j ? 70 * share : Math.min(90, 100 * Math.sqrt(share));
                      return (
                        <td
                          key={j}
                          className="h-9 rounded-[2px]"
                          style={{
                            background: n
                              ? `color-mix(in srgb, var(${i === j ? "--wood" : "--trail"}) ${strength.toFixed(0)}%, var(--muted))`
                              : "var(--muted)",
                            color: strength > 45 ? "var(--card)" : undefined,
                          }}
                          title={`${run.labels[i]} read as ${run.labels[j]}: ${n} of ${all}`}
                        >
                          {n || ""}
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
            </tbody>
            <tfoot>
              <tr>
                <td />
                <td colSpan={size} className="text-muted-foreground pt-1">
                  Read as
                </td>
              </tr>
            </tfoot>
          </table>
        </div>
      </section>
      <section className="min-w-0">
        <h3 className="font-semibold">Each class</h3>
        <p className="text-muted-foreground figures mt-1">Macro F1 {run.macro_f1.toFixed(3)}</p>
        <table className="figures mt-4 w-full">
          <thead className="text-muted-foreground text-left text-xs">
            <tr>
              <th className="pb-1.5 font-medium">Class</th>
              <th
                className="pb-1.5 text-right font-medium"
                title="Of the images read as this class, how many were"
              >
                Precision
              </th>
              <th
                className="pb-1.5 text-right font-medium"
                title="Of the images of this class, how many were found"
              >
                Recall
              </th>
              <th className="pb-1.5 text-right font-medium">F1</th>
            </tr>
          </thead>
          <tbody>
            {run.classes.map((c) => (
              <tr key={c.label} className="border-t">
                <td className="py-1.5 font-medium">{c.label}</td>
                <td className="text-right">{percent(c.precision, 1)}</td>
                <td className="text-right">{percent(c.recall, 1)}</td>
                <td className="text-right">{c.f1.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}

function MistakeCard({ mistake, labels }: { mistake: Mistake; labels: string[] }) {
  const { pixels, truth, predicted, confidence } = mistake;
  const paint = useCallback(
    (i: number): [number, number, number, number] => {
      const v = 255 - bytes(pixels)[i];
      return [v, v, v, 255];
    },
    [pixels],
  );
  return (
    <li>
      <Pixels
        paint={paint}
        label={`A test image of ${labels[truth]}`}
        className="rounded-sm border"
      />
      <p className="mt-1.5 leading-snug">
        <span className="font-semibold">{labels[truth]}</span>, read as{" "}
        <span className="text-trail font-semibold">{labels[predicted]}</span>
      </p>
      <p className="text-muted-foreground figures text-xs">{percent(confidence, 1)} sure</p>
    </li>
  );
}

export function Mistakes({ run }: { run: Run }) {
  const wrong =
    run.confusion.flat().reduce((a, b) => a + b, 0) -
    run.confusion.reduce((sum, row, i) => sum + row[i], 0);
  return (
    <section>
      <h3 className="font-semibold">The {run.mistakes.length} mistakes it was most sure of</h3>
      <p className="text-muted-foreground mt-1 max-w-[70ch]">
        {count(wrong)} of the test images were read wrongly. High certainty does not mean that an
        answer is right.
      </p>
      <ul className="mt-4 grid grid-cols-[repeat(auto-fill,minmax(6.5rem,1fr))] gap-x-4 gap-y-5">
        {run.mistakes.map((m, i) => (
          <MistakeCard key={i} mistake={m} labels={run.labels} />
        ))}
      </ul>
    </section>
  );
}

function Histogram({ layer }: { layer: Layer }) {
  const high = Math.log1p(Math.max(...layer.histogram));
  return (
    <figure className="mt-3">
      <div
        className="flex h-24 items-end gap-px border-b"
        role="img"
        aria-label={`Distribution of ${count(layer.inputs * layer.units)} weights`}
      >
        {layer.histogram.map((n, i) => (
          <span
            key={i}
            className="bg-wood flex-1"
            style={{ height: `${(100 * Math.log1p(n)) / high}%` }}
          />
        ))}
      </div>
      <figcaption className="figures text-muted-foreground mt-1 flex justify-between text-xs">
        <span>{layer.histogram_edges[0].toFixed(2)}</span>
        <span>Weights, counted on a log scale</span>
        <span>{layer.histogram_edges.at(-1)?.toFixed(2)}</span>
      </figcaption>
    </figure>
  );
}

export function Layers({ layers }: { layers: Layer[] }) {
  return (
    <div className="grid gap-x-10 gap-y-8 md:grid-cols-2 xl:grid-cols-3">
      {layers.map((layer) => (
        <section key={layer.name}>
          <h3 className="figures font-semibold">
            {layer.name}{" "}
            <span className="text-muted-foreground font-normal">
              {layer.inputs} to {layer.units}
            </span>
          </h3>
          <Histogram layer={layer} />
          <dl className="figures mt-3">
            {(
              [
                ["Parameters", count(layer.parameters)],
                ["Spread of the weights, at the start", layer.initial_std.toFixed(4)],
                ["Spread of the weights, now", layer.weight_std.toFixed(4)],
                ["Gradient, relative to the weights", layer.relative_gradient.toExponential(1)],
                ...(layer.dead_units !== null && layer.mean_activation !== null
                  ? [
                      ["Average output of a unit", layer.mean_activation.toFixed(3)],
                      ["Units that never change", `${layer.dead_units} of ${layer.units}`],
                    ]
                  : []),
              ] as [string, string][]
            ).map(([name, value]) => (
              <div key={name} className="flex justify-between gap-4 border-t py-1.5">
                <dt className="text-muted-foreground">{name}</dt>
                <dd className="font-medium">{value}</dd>
              </div>
            ))}
          </dl>
        </section>
      ))}
    </div>
  );
}
