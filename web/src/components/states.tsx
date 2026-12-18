"use client";

import { useEffect } from "react";

import { Button } from "@/components/ui/button";

/** Holds the place of the content, so that the page does not jump when it arrives. */
export function Loading({ what }: { what: string }) {
  return (
    <div className="bg-card grid min-h-[26rem] place-items-center rounded-md border" role="status">
      <p className="text-muted-foreground animate-pulse">Loading {what}</p>
    </div>
  );
}

/** The server may still be starting, so it is asked again without a click. */
export function Failed({ message, onRetry }: { message: string; onRetry: () => void }) {
  useEffect(() => {
    const timer = setInterval(onRetry, 3000);
    return () => clearInterval(timer);
  }, [onRetry]);
  return (
    <div
      className="bg-card grid min-h-[26rem] place-items-center rounded-md border px-4"
      role="alert"
    >
      <div className="max-w-md text-center">
        <p className="text-lg font-bold">{message}</p>
        <p className="text-muted-foreground mt-1">
          Start it in the project folder. This page connects by itself.
        </p>
        <code className="bg-muted mt-4 block rounded-sm px-4 py-2.5 font-mono">
          python main.py serve
        </code>
        <Button variant="outline" className="mt-4 h-10 px-4" onClick={onRetry}>
          Try now
        </Button>
      </div>
    </div>
  );
}
