"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { toast } from "sonner";

import { PageTitle } from "@/components/page-title";
import { Profile } from "@/components/run/profile";
import { Failed, Loading } from "@/components/states";
import { Button } from "@/components/ui/button";
import { useApi } from "@/components/use-api";
import { api } from "@/lib/api";
import { count, DATASET, duration, parameters, parseLayers, percent, title } from "@/lib/format";
import type { Config, Job } from "@/lib/types";
import { cn } from "@/lib/utils";

const ABOUT: Record<string, string> = {
  baseline: "Nothing against overfitting",
  regularized: "Dropout and L2",
  augmented: "Shifted images, the best on digits",
  deep_wide: "Two more layers, 2.4 times the parameters",
};

const STAGE: Record<string, string> = {
  loading: "Loading the images. The first time, they are downloaded.",
  training: "Training",
  measuring: "Testing and drawing the map",
};

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="grid content-start gap-1">
      <span className="font-medium">{label}</span>
      {children}
    </label>
  );
}

function Group({
  title,
  about,
  columns = "xl:grid-cols-3",
  children,
}: {
  title: string;
  about: string;
  columns?: string;
  children: React.ReactNode;
}) {
  return (
    <section>
      <h2 className="font-bold">{title}</h2>
      <p className="text-muted-foreground">{about}</p>
      <div className={cn("mt-3 grid gap-x-5 gap-y-4 sm:grid-cols-2", columns)}>{children}</div>
    </section>
  );
}

function Settings({
  presets,
  onStart,
}: {
  presets: Config[];
  onStart: (config: Config) => Promise<void>;
}) {
  const [config, setConfig] = useState(presets[0]);
  const [layers, setLayers] = useState(presets[0].hidden_units.join(", "));
  const [numbers, setNumbers] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);

  const hidden = parseLayers(layers);
  const set = (changes: Partial<Config>) => setConfig((c) => ({ ...c, ...changes }));
  const choose = (preset: Config) => {
    setConfig((c) => ({ ...preset, dataset: c.dataset }));
    setLayers(preset.hidden_units.join(", "));
    setNumbers({});
  };
  const LIMITS = {
    learning_rate: [0.000001, 10],
    batch_size: [8, 2048],
    epochs: [1, 100],
    early_stopping_patience: [1, 100],
    dropout_rate: [0, 0.95],
    l2_lambda: [0, 1],
  } as const;
  type Name = keyof typeof LIMITS;
  const wrong = (name: Name) => {
    const text = numbers[name];
    if (text === undefined) return false;
    const [low, high] = LIMITS[name];
    const value = Number(text);
    const whole = name === "batch_size" || name === "epochs" || name === "early_stopping_patience";
    return (
      text.trim() === "" || !(value >= low && value <= high) || (whole && !Number.isInteger(value))
    );
  };
  const number = (name: Name, label: string) => (
    <Field label={label}>
      <input
        className="field figures"
        inputMode="decimal"
        value={numbers[name] ?? String(config[name])}
        aria-invalid={wrong(name)}
        onChange={(e) => {
          const text = e.target.value;
          setNumbers((n) => ({ ...n, [name]: text }));
          if (text.trim() && Number.isFinite(Number(text))) set({ [name]: Number(text) });
        }}
      />
      {wrong(name) && (
        <span className="text-destructive text-xs">
          From {LIMITS[name][0]} to {LIMITS[name][1]}
        </span>
      )}
    </Field>
  );
  const invalid = !hidden || !config.name.trim() || (Object.keys(LIMITS) as Name[]).some(wrong);

  return (
    <form
      className="grid gap-6 lg:grid-cols-[17rem_minmax(0,1fr)]"
      onSubmit={async (event) => {
        event.preventDefault();
        if (invalid || !hidden) return;
        setBusy(true);
        await onStart({ ...config, hidden_units: hidden });
        setBusy(false);
      }}
    >
      <fieldset>
        <legend className="font-medium">Start from</legend>
        <div className="mt-2 grid gap-1.5">
          {presets.map((p) => (
            <label
              key={p.name}
              className="bg-card has-checked:border-trail has-focus-visible:ring-ring/50 cursor-pointer rounded-md border px-3 py-2 has-checked:shadow-[inset_3px_0_0_var(--trail)] has-focus-visible:ring-3"
            >
              <input
                type="radio"
                name="preset"
                className="sr-only"
                defaultChecked={p === presets[0]}
                onChange={() => choose(p)}
              />
              <span className="block font-semibold">{title(p.name)}</span>
              <span className="text-muted-foreground">{ABOUT[p.name]}</span>
            </label>
          ))}
        </div>
      </fieldset>
      <div className="bg-card rounded-md border p-4 sm:p-6">
        <div className="grid gap-7">
          <Group
            title="The network"
            about="What it learns from, and how large it is."
            columns="xl:grid-cols-4"
          >
            <Field label="Images">
              <select
                className="field"
                value={config.dataset}
                onChange={(e) => set({ dataset: e.target.value as Config["dataset"] })}
              >
                <option value="mnist">{DATASET.mnist}, digits</option>
                <option value="fashion_mnist">{DATASET.fashion_mnist}, clothes</option>
              </select>
            </Field>
            <Field label="Name">
              <input
                className="field"
                value={config.name}
                maxLength={40}
                onChange={(e) => set({ name: e.target.value.replace(/[^\p{L}\p{N}_ .-]/gu, "") })}
              />
            </Field>
            <Field label="Hidden layers">
              <input
                className="field figures"
                value={layers}
                onChange={(e) => setLayers(e.target.value)}
                aria-invalid={!hidden}
              />
              <span
                className={
                  hidden ? "text-muted-foreground figures text-xs" : "text-destructive text-xs"
                }
              >
                {hidden
                  ? `${count(parameters(hidden))} parameters`
                  : "Up to six sizes from 1 to 1024, such as 256, 128"}
              </span>
            </Field>
            <Field label="Activation">
              <select
                className="field"
                value={config.activation}
                onChange={(e) => set({ activation: e.target.value as Config["activation"] })}
              >
                <option value="relu">ReLU</option>
                <option value="leaky_relu">Leaky ReLU</option>
                <option value="tanh">Tanh</option>
                <option value="sigmoid">Sigmoid</option>
              </select>
            </Field>
          </Group>
          <Group title="The training" about="How it moves down, and when it stops.">
            <Field label="Optimizer">
              <select
                className="field"
                value={config.optimizer}
                onChange={(e) => set({ optimizer: e.target.value as Config["optimizer"] })}
              >
                <option value="adam">Adam</option>
                <option value="sgd_momentum">SGD with momentum</option>
              </select>
            </Field>
            {number("learning_rate", "Learning rate")}
            <Field label="Rate over time">
              <select
                className="field"
                value={config.lr_schedule}
                onChange={(e) => set({ lr_schedule: e.target.value as Config["lr_schedule"] })}
              >
                <option value="constant">Constant</option>
                <option value="cosine">Cosine, falls smoothly</option>
                <option value="step">Halved every 10 epochs</option>
              </select>
            </Field>
            {number("batch_size", "Images per step")}
            {number("epochs", "Epochs, at most")}
            {number("early_stopping_patience", "Stop after epochs without progress")}
          </Group>
          <Group
            title="Against overfitting"
            about="What keeps it from memorising the training images."
          >
            {number("dropout_rate", "Dropout")}
            {number("l2_lambda", "L2")}
            <label className="flex min-h-10 self-end items-center gap-2.5 font-medium">
              <input
                type="checkbox"
                className="accent-trail size-4.5"
                checked={config.augmentation}
                onChange={(e) => set({ augmentation: e.target.checked })}
              />
              Shift training images by up to 2 pixels
            </label>
          </Group>
        </div>
        <Button
          type="submit"
          className="mt-7 h-11 w-full px-6 sm:w-auto"
          disabled={invalid || busy}
        >
          Start training
        </Button>
      </div>
    </form>
  );
}

function Progress({ job, onStop }: { job: Job; onStop: () => void }) {
  const { config, epochs } = job;
  if (!config) return null;
  const done = epochs.length;
  const average = done ? epochs.reduce((s, e) => s + e.seconds, 0) / done : 0;
  return (
    <section className="bg-card rounded-md border p-4 sm:p-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-lg font-bold">
            {title(config.name)} on {DATASET[config.dataset]}
          </h2>
          <p className="text-muted-foreground figures mt-0.5" aria-live="polite">
            {job.stopping ? "Stopping after this step" : STAGE[job.stage]}
            {job.stage === "training" &&
              !job.stopping &&
              done > 0 &&
              `, epoch ${done + 1} of ${config.epochs}, at most ${duration(average * (config.epochs - done))} left`}
          </p>
        </div>
        {job.stage === "training" && (
          <Button variant="outline" className="h-10 px-4" onClick={onStop} disabled={job.stopping}>
            Stop
          </Button>
        )}
      </div>
      {done > 0 ? (
        <>
          <p className="figures mt-5">
            <span className="text-5xl font-bold tracking-[-0.03em]">
              {percent(epochs[done - 1].val_accuracy)}
            </span>{" "}
            <span className="text-muted-foreground">of the validation images right</span>
          </p>
          <div className="mt-5">
            <Profile epochs={epochs} total={config.epochs} />
          </div>
        </>
      ) : (
        <p className="text-muted-foreground py-20 text-center">
          The first epoch takes a few seconds.
        </p>
      )}
    </section>
  );
}

export default function Train() {
  const router = useRouter();
  const presets = useApi<Config[]>("/presets");
  const [job, setJob] = useState<Job | null>(null);
  const [watching, setWatching] = useState(false);
  const running = job?.status === "running";

  useEffect(() => {
    if (!presets.data) return;
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    const look = async () => {
      const state = await api<Job>("/training").catch(() => null);
      if (!alive) return;
      if (state) {
        setJob(state);
        if (state.status === "running") setWatching(true);
      }
      if (!state || state.status === "running") timer = setTimeout(look, 500);
    };
    void look();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [presets.data, running]);

  useEffect(() => {
    if (watching && job?.status === "done" && job.run_id) router.push(`/?run=${job.run_id}`);
  }, [watching, job, router]);

  if (presets.error) return <Failed message={presets.error} onRetry={presets.reload} />;
  if (!presets.data || !job) return <Loading what="settings" />;
  const call = async (method: "POST" | "DELETE", config?: Config) => {
    try {
      setJob(await api<Job>("/training", config, method));
      if (config) setWatching(true);
    } catch (error) {
      toast.error((error as Error).message);
    }
  };
  return (
    <>
      <PageTitle
        title="Train a network"
        about="Choose a starting point, change what you like, and watch the loss fall epoch by epoch."
      />
      {job.status === "failed" && (
        <p className="text-destructive mb-4 font-medium" role="alert">
          {job.problem}
        </p>
      )}
      {running || (watching && job.status === "done") ? (
        <Progress job={job} onStop={() => void call("DELETE")} />
      ) : (
        <Settings presets={presets.data} onStart={(config) => call("POST", config)} />
      )}
    </>
  );
}
