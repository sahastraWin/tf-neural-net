"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense } from "react";

import { PageTitle } from "@/components/page-title";
import { RunPicker } from "@/components/run/run-picker";
import { RunView } from "@/components/run/run-view";
import { Failed, Loading } from "@/components/states";
import { buttonVariants } from "@/components/ui/button";
import { useApi } from "@/components/use-api";
import type { Run, Summary } from "@/lib/types";

function Runs() {
  const router = useRouter();
  const asked = useSearchParams().get("run");
  const list = useApi<Summary[]>("/runs");
  // Without a choice: the newest own run, or else the regularized network that comes along.
  const first =
    list.data?.find((r) => !r.pretrained) ??
    list.data?.find((r) => r.config.name === "regularized" && r.config.dataset === "mnist");
  const id = asked ?? first?.id ?? list.data?.[0]?.id ?? null;
  const run = useApi<Run>(id && list.data ? `/runs/${encodeURIComponent(id)}` : null);

  if (list.error) return <Failed message={list.error} onRetry={list.reload} />;
  if (!list.data) return <Loading what="runs" />;
  if (!id)
    return (
      <div className="py-24 text-center">
        <h1 className="text-2xl font-bold">There are no runs yet</h1>
        <p className="text-muted-foreground mt-1">Train a network to see how it learns.</p>
        <Link href="/train" className={buttonVariants({ className: "mt-4 h-10 px-4" })}>
          Train a network
        </Link>
      </div>
    );
  const known = list.data.find((r) => r.id === id);
  return (
    <>
      <PageTitle
        title="The way down to a low loss"
        about="Each dot is one epoch of training, on a map of the loss around it."
      >
        <RunPicker
          runs={list.data}
          value={known ? id : ""}
          onChange={(next) => router.push(`/?run=${next}`)}
        />
      </PageTitle>
      {run.error ? (
        <p className="text-destructive py-24 text-center font-medium" role="alert">
          {run.error} Choose another one above.
        </p>
      ) : run.data ? (
        <RunView
          key={run.data.id}
          run={run.data}
          pretrained={known?.pretrained ?? true}
          onDeleted={list.reload}
        />
      ) : (
        <Loading what="the run" />
      )}
    </>
  );
}

export default function Page() {
  return (
    <Suspense fallback={<Loading what="runs" />}>
      <Runs />
    </Suspense>
  );
}
