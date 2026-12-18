"use client";

import Link from "next/link";

import { PageTitle } from "@/components/page-title";
import { Failed, Loading } from "@/components/states";
import { useApi } from "@/components/use-api";
import { count, DATASET, duration, moment, percent, title } from "@/lib/format";
import { ticks } from "@/lib/map";
import type { Summary } from "@/lib/types";

/** Test and training accuracy on one line. The bar between them is the gap. */
function Gap({ run, low }: { run: Summary; low: number }) {
  const at = (v: number) => ((v - low) / (1 - low)) * 100;
  const [test, train] = [at(run.test.accuracy), at(run.train.accuracy)];
  return (
    <div
      className="relative h-9"
      role="img"
      aria-label={`Test ${percent(run.test.accuracy)}, training ${percent(run.train.accuracy)}`}
    >
      <span className="bg-border absolute inset-x-0 top-1/2 h-px" />
      <span
        className="bg-trail/35 absolute top-1/2 h-2 -translate-y-1/2"
        style={{ left: `${Math.min(test, train)}%`, width: `${Math.abs(train - test)}%` }}
      />
      <span
        className="bg-trail absolute top-1/2 size-3.5 -translate-1/2 rounded-full"
        style={{ left: `${test}%` }}
      />
      <span
        className="border-wood bg-card absolute top-1/2 size-3.5 -translate-1/2 rounded-full border-3"
        style={{ left: `${train}%` }}
      />
    </div>
  );
}

function Group({ dataset, runs }: { dataset: Summary["config"]["dataset"]; runs: Summary[] }) {
  const lowest = Math.min(...runs.flatMap((r) => [r.test.accuracy, r.train.accuracy]));
  const low = Math.max(0, lowest - (1 - lowest) * 0.15);
  const closest = runs.reduce((a, b) => (Math.abs(b.gap) < Math.abs(a.gap) ? b : a));
  return (
    <section className="bg-card min-w-0 rounded-md border px-4 py-5 sm:px-6">
      <h2 className="text-lg font-bold">{DATASET[dataset]}</h2>
      <div className="-mx-4 overflow-x-auto px-4 sm:mx-0 sm:px-0">
        <table className="figures mt-3 w-full min-w-[52rem] border-separate border-spacing-0">
          <thead className="text-muted-foreground text-left text-xs">
            <tr className="*:pb-2 *:font-medium">
              <th className="bg-card sticky left-0 z-10">Run</th>
              <th className="w-[34%] px-4">
                <span className="relative block h-4">
                  {ticks(low, 1, 5).map((t) => (
                    <span
                      key={t}
                      className="absolute -translate-x-1/2"
                      style={{ left: `${((t - low) / (1 - low)) * 100}%` }}
                    >
                      {Number((100 * t).toFixed(2))}%
                    </span>
                  ))}
                </span>
              </th>
              <th className="text-right">Test</th>
              <th className="text-right">Training</th>
              <th className="text-right">Gap</th>
              <th className="text-right">Parameters</th>
              <th className="text-right">Best epoch</th>
              <th className="text-right">Time</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((r) => (
              <tr key={r.id} className="group/row hover:bg-muted/50 *:border-t">
                <td className="bg-card sticky left-0 z-10 py-2 pr-3 group-hover/row:bg-[color-mix(in_srgb,var(--muted)_50%,var(--card))]">
                  <Link
                    href={`/?run=${r.id}`}
                    className="focus-visible:ring-ring/50 font-semibold underline decoration-transparent underline-offset-3 outline-none hover:decoration-current focus-visible:ring-3"
                  >
                    {title(r.config.name)}
                  </Link>
                  {runs.length > 1 && r === runs[0] && (
                    <span className="bg-trail text-primary-foreground ml-2 rounded-sm px-1.5 py-0.5 text-xs font-semibold">
                      Best
                    </span>
                  )}
                  <span className="text-muted-foreground block text-xs">
                    {[784, ...r.config.hidden_units, 10].join(", ")}
                    {!r.pretrained && `, trained ${moment(r.created_at)}`}
                  </span>
                </td>
                <td className="px-4">
                  <Gap run={r} low={low} />
                </td>
                <td className="text-right font-semibold">{percent(r.test.accuracy)}</td>
                <td className="text-right">{percent(r.train.accuracy)}</td>
                <td
                  className={
                    r === closest && runs.length > 1
                      ? "text-wood text-right font-semibold"
                      : "text-right"
                  }
                  title={r === closest && runs.length > 1 ? "The smallest gap" : undefined}
                >
                  {(100 * r.gap).toFixed(2)}
                </td>
                <td className="text-right">{count(r.parameters)}</td>
                <td className="text-right">
                  {r.best_epoch} of {r.epochs}
                </td>
                <td className="text-right">{duration(r.seconds)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export default function Compare() {
  const { data, error, reload } = useApi<Summary[]>("/runs");
  if (error) return <Failed message={error} onRetry={reload} />;
  if (!data) return <Loading what="runs" />;
  const sorted = [...data].sort((a, b) => b.test.accuracy - a.test.accuracy);
  return (
    <>
      <PageTitle
        title="Which settings do better on new images?"
        about="A long bar means that a network does much better on images it has learned from. A short bar is only good news if the test accuracy stays high."
      />
      <p className="flex flex-wrap gap-x-5 gap-y-1">
        <span className="inline-flex items-center gap-2">
          <span className="bg-trail size-3.5 rounded-full" /> Test images, never used for learning
        </span>
        <span className="inline-flex items-center gap-2">
          <span className="border-wood bg-card size-3.5 rounded-full border-3" /> Training images
        </span>
      </p>
      <div className="mt-4 grid gap-5">
        {(["mnist", "fashion_mnist"] as const).map((dataset) => {
          const runs = sorted.filter((r) => r.config.dataset === dataset);
          return runs.length > 0 && <Group key={dataset} dataset={dataset} runs={runs} />;
        })}
        {data.length === 0 && (
          <p className="text-muted-foreground py-16 text-center">There are no runs yet.</p>
        )}
      </div>
    </>
  );
}
