import type { Config } from "./types.ts";

export const DATASET: Record<Config["dataset"], string> = {
  mnist: "MNIST",
  fashion_mnist: "Fashion-MNIST",
};

export const percent = (share: number, digits = 2) => `${(100 * share).toFixed(digits)}%`;

export const points = (share: number) => `${(100 * share).toFixed(2)} points`;

export const count = (n: number) => n.toLocaleString("en-US");

export const title = (name: string) =>
  name.charAt(0).toUpperCase() + name.slice(1).replaceAll("_", " ");

export function duration(seconds: number): string {
  if (seconds < 60) return `${Math.round(seconds)} s`;
  const whole = Math.round(seconds);
  return `${Math.floor(whole / 60)} min ${whole % 60} s`;
}

/** "16 Dec, 10:32" */
export const moment = (time: string) =>
  new Date(time).toLocaleString("en-GB", {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });

/** Enough digits to tell two losses apart, whatever their size. */
export const loss = (value: number) =>
  value === 0 ? "0" : value.toFixed(value >= 1 ? 2 : value >= 0.1 ? 3 : 4);

/** Weights and biases of the network that a config describes. */
export function parameters(hidden: number[], inputs = 784, classes = 10): number {
  let total = 0;
  for (const units of [...hidden, classes]) {
    total += (inputs + 1) * units;
    inputs = units;
  }
  return total;
}

/** "256, 128" to [256, 128]. Null if it is not a list of layer sizes. */
export function parseLayers(text: string): number[] | null {
  const parts = text.split(/[\s,]+/).filter(Boolean);
  const sizes = parts.map(Number);
  const valid = sizes.every((n) => Number.isInteger(n) && n >= 1 && n <= 1024);
  return valid && sizes.length <= 6 ? sizes : null;
}
