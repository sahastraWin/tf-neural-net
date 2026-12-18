"use client";

import { Pause, Play, Trash2 } from "lucide-react";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { toast } from "sonner";

import { DescentMap, LossScale } from "@/components/run/descent-map";
import { Layers, Mistakes, Results } from "@/components/run/details";
import { Profile } from "@/components/run/profile";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api } from "@/lib/api";
import { count, duration, loss, percent, points } from "@/lib/format";
import type { Run } from "@/lib/types";

function settings(run: Run): [string, string][] {
  const c = run.config;
  return [
    ["Layers", [784, ...c.hidden_units, 10].join(", ")],
    ["Parameters", count(run.parameters)],
    [
      "Optimizer",
      `${c.optimizer === "adam" ? "Adam" : "SGD with momentum"}, rate ${c.learning_rate}, ${c.lr_schedule}`,
    ],
    ["Dropout", c.dropout_rate ? percent(c.dropout_rate, 0) : "None"],
    ["L2", c.l2_lambda ? String(c.l2_lambda) : "None"],
    ["Shifted images", c.augmentation ? "Up to 2 pixels" : "No"],
    [
      "Training time",
      `${duration(run.seconds)}, ${count(Math.round(run.samples_per_second))} images/s`,
    ],
  ];
}

export function RunView({
  run,
  pretrained,
  onDeleted,
}: {
  run: Run;
  pretrained: boolean;
  onDeleted: () => void;
}) {
  const [epoch, setEpoch] = useState(run.best_epoch);
  const [playing, setPlaying] = useState(false);
  const router = useRouter();
  const last = run.epochs.length;

  // One step per epoch, and at the end back to the best one, as the training itself does.
  useEffect(() => {
    if (!playing) return;
    const pace = Math.min(Math.max(6000 / last, 120), 600);
    const timer = setTimeout(
      () => {
        if (epoch < last) return setEpoch(epoch + 1);
        setPlaying(false);
        setEpoch(run.best_epoch);
      },
      epoch === last ? 900 : pace,
    );
    return () => clearTimeout(timer);
  }, [playing, epoch, last, run.best_epoch]);

  const play = () => {
    if (!playing && (epoch === run.best_epoch || epoch === last)) setEpoch(0);
    setPlaying(!playing);
  };
  const goTo = (next: number) => {
    setPlaying(false);
    setEpoch(next);
  };
  const end = run.cancelled
    ? "stopped by you"
    : run.early_stopped
      ? `stopped after ${run.epochs.length}, with no progress for ${run.config.early_stopping_patience}`
      : `all ${run.epochs.length} epochs done`;

  return (
    <article>
      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_19rem]">
        <div className="bg-card min-w-0 rounded-md border p-3 sm:p-4">
          <DescentMap landscape={run.landscape} epoch={epoch} best={run.best_epoch} />
          <div className="figures mt-3 flex flex-wrap items-center gap-x-4 gap-y-1">
            <Button className="h-10 w-full px-4 sm:w-40" onClick={play}>
              {playing ? <Pause /> : <Play />}
              {playing ? "Pause" : "Walk the trail"}
            </Button>
            <label className="flex min-w-0 flex-1 items-center gap-3">
              <span className="text-muted-foreground">Epoch</span>
              <input
                type="range"
                min={0}
                max={run.epochs.length}
                value={epoch}
                onChange={(e) => goTo(Number(e.target.value))}
                className="accent-trail h-10 min-w-0 flex-1"
              />
            </label>
            <span className="w-28 text-right font-medium">
              {epoch === 0
                ? "Not trained"
                : `${epoch}, loss ${loss(run.epochs[epoch - 1].val_loss)}`}
            </span>
          </div>
          <div className="mt-2 flex flex-wrap items-center justify-between gap-x-6 gap-y-1">
            <LossScale losses={run.landscape.losses} />
            <p className="text-muted-foreground text-xs">The flag marks the best epoch.</p>
          </div>
          <div className="mt-4 border-t pt-4">
            <Profile epochs={run.epochs} epoch={epoch} best={run.best_epoch} onEpoch={goTo} />
          </div>
        </div>

        <aside>
          <p className="text-muted-foreground">Test images read correctly</p>
          <p className="figures mt-1 text-6xl leading-none font-bold tracking-[-0.03em]">
            {(100 * run.test.accuracy).toFixed(2)}
            <span className="text-3xl">%</span>
          </p>
          <p className="figures mt-3">
            It gets {percent(run.train.accuracy)} of the training images right, a gap of{" "}
            {points(run.train.accuracy - run.test.accuracy)}.
          </p>
          <p className="text-muted-foreground figures mt-2">
            Epoch {run.best_epoch} was kept: {end}.
          </p>
          <dl className="figures mt-5">
            {settings(run).map(([name, value]) => (
              <div key={name} className="flex justify-between gap-4 border-t py-2">
                <dt className="text-muted-foreground shrink-0">{name}</dt>
                <dd className="text-right font-medium">{value}</dd>
              </div>
            ))}
          </dl>
          <details className="mt-2 border-t pt-2">
            <summary className="cursor-pointer py-1.5 font-medium">How to read the map</summary>
            <p className="text-muted-foreground mt-1">
              The network has {count(run.parameters)} parameters, so its real surface cannot be
              drawn. This is a flat cut through it, along the two directions in which training moved
              most. They hold {percent(run.landscape.explained, 0)} of the movement. Lines join
              points with the same loss on 2,000 validation images. Each dot is one epoch.
            </p>
          </details>
          {!pretrained && (
            <AlertDialog>
              <AlertDialogTrigger
                render={
                  <Button variant="ghost" className="text-muted-foreground mt-3 -ml-3 h-10 px-3" />
                }
              >
                <Trash2 /> Delete this run
              </AlertDialogTrigger>
              <AlertDialogContent>
                <AlertDialogHeader>
                  <AlertDialogTitle>Delete {run.config.name}?</AlertDialogTitle>
                  <AlertDialogDescription>
                    Its results and trained weights are removed and cannot be restored.
                  </AlertDialogDescription>
                </AlertDialogHeader>
                <AlertDialogFooter>
                  <AlertDialogCancel>Keep</AlertDialogCancel>
                  <AlertDialogAction
                    onClick={() =>
                      api(`/runs/${run.id}`, undefined, "DELETE").then(
                        () => {
                          router.replace("/");
                          onDeleted();
                        },
                        (e: Error) => toast.error(e.message),
                      )
                    }
                  >
                    Delete
                  </AlertDialogAction>
                </AlertDialogFooter>
              </AlertDialogContent>
            </AlertDialog>
          )}
        </aside>
      </div>

      <Tabs
        defaultValue="results"
        className="bg-card mt-6 gap-6 rounded-md border px-4 pb-6 sm:px-6"
      >
        <div className="-mx-4 overflow-x-auto overflow-y-hidden border-b px-4 [scrollbar-width:none] sm:-mx-6 sm:px-6">
          <TabsList variant="line" className="h-12! gap-5 p-0">
            {(
              [
                ["results", "Results"],
                ["mistakes", "Mistakes"],
                ["layers", "Inside the layers"],
              ] as const
            ).map(([value, label]) => (
              <TabsTrigger
                key={value}
                value={value}
                className="after:bg-trail h-full px-0.5 after:bottom-0!"
              >
                {label}
              </TabsTrigger>
            ))}
          </TabsList>
        </div>
        <TabsContent value="results">
          <Results run={run} />
        </TabsContent>
        <TabsContent value="mistakes">
          <Mistakes run={run} />
        </TabsContent>
        <TabsContent value="layers">
          <Layers layers={run.layers} />
        </TabsContent>
      </Tabs>
    </article>
  );
}
