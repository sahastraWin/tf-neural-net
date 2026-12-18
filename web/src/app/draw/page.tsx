"use client";

import { Eraser, Upload } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";

import { PageTitle } from "@/components/page-title";
import { Pad } from "@/components/pad";
import { Pixels } from "@/components/pixels";
import { RunPicker } from "@/components/run/run-picker";
import { Failed, Loading } from "@/components/states";
import { Button } from "@/components/ui/button";
import { useApi } from "@/components/use-api";
import { api } from "@/lib/api";
import { percent } from "@/lib/format";
import type { Prediction, Summary } from "@/lib/types";

function Answer({ prediction }: { prediction: Prediction }) {
  const { pixels, influence, hidden, labels, predicted, probabilities } = prediction;
  const plain = useCallback(
    (i: number): [number, number, number, number] => {
      const v = Math.round(255 * pixels[i]);
      return [v, v, v, 255];
    },
    [pixels],
  );
  const strongest = Math.max(...influence.map(Math.abs), 1e-9);
  const why = useCallback(
    (i: number): [number, number, number, number] => {
      const share = Math.sqrt(Math.abs(influence[i]) / strongest);
      const color = influence[i] > 0 ? [148, 196, 108] : [255, 124, 181];
      return [...color.map((c) => Math.round(c * share)), 255] as [number, number, number, number];
    },
    [influence, strongest],
  );
  return (
    <div className="grid gap-8 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)]">
      <section aria-live="polite">
        <p className="text-muted-foreground">The network reads</p>
        <p className="mt-1 text-6xl leading-none font-bold tracking-[-0.03em]">
          {labels[predicted]}
        </p>
        <ol className="figures mt-5 grid gap-1.5">
          {labels.map((label, i) => (
            <li key={label} className="grid grid-cols-[5.5rem_1fr_3.5rem] items-center gap-3">
              <span className={i === predicted ? "font-semibold" : "text-muted-foreground"}>
                {label}
              </span>
              <span className="bg-muted h-3 rounded-[2px]">
                <span
                  className={`block h-full rounded-[2px] ${i === predicted ? "bg-trail" : "bg-wood"}`}
                  style={{ width: `${100 * probabilities[i]}%` }}
                />
              </span>
              <span className="text-right">{percent(probabilities[i], 1)}</span>
            </li>
          ))}
        </ol>
        <p className="text-muted-foreground mt-4">
          It has to choose one of these ten, even if you draw a cat. It cannot say that it does not
          know.
        </p>
      </section>
      <section>
        <div className="grid grid-cols-2 gap-5">
          <figure>
            <Pixels paint={plain} label="The drawing as 28 by 28 pixels" className="rounded-sm" />
            <figcaption className="mt-2">
              <span className="font-semibold">What it is given.</span>{" "}
              <span className="text-muted-foreground">
                Cut out, centred and scaled to 784 numbers.
              </span>
            </figcaption>
          </figure>
          <figure>
            <Pixels
              paint={why}
              label={`Pixels that speak for and against ${labels[predicted]}`}
              className="rounded-sm"
            />
            <figcaption className="mt-2">
              <span className="font-semibold">Why.</span>{" "}
              <span className="text-muted-foreground">
                Green pixels raised the score of {labels[predicted]}, pink ones lowered it.
              </span>
            </figcaption>
          </figure>
        </div>
        {hidden.map((units, layer) => (
          <div key={layer} className="mt-5">
            <h3 className="figures font-semibold">
              Hidden layer {layer + 1}{" "}
              <span className="text-muted-foreground font-normal">
                {units.filter((u) => u > 0.01).length} of {units.length} units respond
              </span>
            </h3>
            <div className="mt-1.5 grid grid-cols-[repeat(auto-fill,0.625rem)] gap-0.5" aria-hidden>
              {units.map((u, i) => (
                <span
                  key={i}
                  className="aspect-square rounded-[1px]"
                  style={{
                    background: `color-mix(in srgb, var(--trail) ${Math.round(100 * u)}%, var(--muted))`,
                  }}
                />
              ))}
            </div>
          </div>
        ))}
      </section>
    </div>
  );
}

/** A printed digit, for those who do not want to draw. */
function printed(digit: number): string {
  const sheet = document.createElement("canvas");
  sheet.width = sheet.height = 560;
  const context = sheet.getContext("2d");
  if (!context) return "";
  context.fillStyle = "white";
  context.fillRect(0, 0, 560, 560);
  context.fillStyle = "black";
  context.font = '500 440px "Overpass Variable", sans-serif';
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.fillText(String(digit), 280, 300);
  return sheet.toDataURL("image/png");
}

export default function Draw() {
  const list = useApi<Summary[]>("/runs");
  const [chosen, setChosen] = useState<string | null>(null);
  const [picture, setPicture] = useState<string | null>(null);
  const [result, setResult] = useState<{ prediction?: Prediction; problem?: string }>({});
  const upload = useRef<HTMLInputElement>(null);

  // The best network for digits, unless another one is chosen.
  const best = list.data
    ?.filter((r) => r.config.dataset === "mnist")
    .sort((a, b) => b.test.accuracy - a.test.accuracy)[0];
  const id = chosen ?? best?.id ?? list.data?.[0]?.id ?? null;
  const clothes = list.data?.find((r) => r.id === id)?.config.dataset === "fashion_mnist";

  useEffect(() => {
    if (!picture || !id) return;
    let alive = true;
    api<Prediction>("/predict", { run_id: id, image: picture }).then(
      (prediction) => alive && setResult({ prediction }),
      (error: Error) => alive && setResult({ problem: error.message }),
    );
    return () => {
      alive = false;
    };
  }, [picture, id]);

  if (list.error) return <Failed message={list.error} onRetry={list.reload} />;
  if (!list.data) return <Loading what="networks" />;
  if (!id)
    return (
      <p className="text-muted-foreground py-24 text-center">
        Train a network first. Then it can read your drawing.
      </p>
    );

  const read = (file: File | undefined) => {
    if (!file) return;
    if (file.size > 5_000_000) return setResult({ problem: "The file is larger than 5 MB." });
    const reader = new FileReader();
    reader.onload = () => setPicture(String(reader.result));
    reader.readAsDataURL(file);
  };

  return (
    <>
      <PageTitle
        title={clothes ? "Draw a piece of clothing" : "Draw a digit from 0 to 9"}
        about="The network answers after every stroke, and shows which pixels led it there."
      >
        <RunPicker runs={list.data} value={id} onChange={setChosen} />
      </PageTitle>
      <div className="bg-card grid gap-8 rounded-md border p-4 sm:p-6 lg:grid-cols-[20rem_minmax(0,1fr)]">
        <div className="mx-auto w-full max-w-80">
          <Pad picture={picture} onChange={setPicture} />
          <div className="mt-3 flex gap-2">
            <Button
              variant="outline"
              className="h-10 flex-1"
              onClick={() => {
                setPicture(null);
                setResult({});
              }}
            >
              <Eraser /> Clear
            </Button>
            <Button
              variant="outline"
              className="h-10 flex-1"
              onClick={() => upload.current?.click()}
            >
              <Upload /> Upload
            </Button>
            <input
              ref={upload}
              type="file"
              accept="image/*"
              hidden
              onChange={(e) => {
                read(e.target.files?.[0]);
                e.target.value = "";
              }}
            />
          </div>
          {!clothes && (
            <div className="mt-5">
              <p className="text-muted-foreground">Or try a printed digit</p>
              <div className="mt-1.5 grid grid-cols-5 gap-1.5">
                {Array.from({ length: 10 }, (_, digit) => (
                  <Button
                    key={digit}
                    variant="secondary"
                    className="h-10 w-full text-base font-semibold"
                    onClick={() => setPicture(printed(digit))}
                  >
                    {digit}
                  </Button>
                ))}
              </div>
            </div>
          )}
        </div>
        {result.problem ? (
          <p className="text-destructive self-center text-center font-medium" role="alert">
            {result.problem}
          </p>
        ) : result.prediction && picture ? (
          <Answer prediction={result.prediction} />
        ) : (
          <p className="text-muted-foreground m-auto max-w-[40ch] py-10 text-center">
            {clothes
              ? "Upload a photo of one item on a plain background, or sketch its filled shape."
              : "The answer appears here, with the pixels that led to it and the units that responded."}
          </p>
        )}
      </div>
    </>
  );
}
