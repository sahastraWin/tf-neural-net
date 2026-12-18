/** Geometry of the descent map and of the profile under it. */

/** Heights at equal ratios. The loss falls from 2.3 to 0.05, so equal steps would miss the valley. */
export function levels(losses: number[][], n = 16): number[] {
  const all = losses.flat().filter(Number.isFinite);
  const low = Math.max(Math.min(...all), 1e-4);
  const high = Math.max(...all, low * 1.01);
  return Array.from({ length: n }, (_, i) => low * (high / low) ** (i / n));
}

type Ring = number[][];

/** d3-contour puts the value of cell i at i + 0.5. North is up, so y is turned over. */
export function ringPath(rings: Ring[][], n: number, width: number, height: number): string {
  return rings
    .flat()
    .map(
      (ring) =>
        ring
          .map(([x, y], i) => {
            const px = ((x - 0.5) / (n - 1)) * width;
            const py = height - ((y - 0.5) / (n - 1)) * height;
            return `${i ? "L" : "M"}${px.toFixed(1)},${py.toFixed(1)}`;
          })
          .join("") + "Z",
    )
    .join("");
}

/** Where the number of a contour line goes: on its longest piece, away from the edge and the trail. */
export function labelSpot(
  rings: Ring[][],
  n: number,
  width: number,
  height: number,
  trail: readonly (readonly [number, number])[] = [],
): [number, number] | null {
  const inside = rings
    .flat()
    .map((ring) => ring.filter(([x, y]) => x > 2 && y > 2 && x < n - 2 && y < n - 2))
    .sort((a, b) => b.length - a.length)[0];
  if (!inside || inside.length < 8) return null;
  const spots = [0.3, 0.5, 0.7, 0.15, 0.85].map((share): [number, number] => {
    const [x, y] = inside[Math.floor(inside.length * share)];
    return [((x - 0.5) / (n - 1)) * width, height - ((y - 0.5) / (n - 1)) * height];
  });
  const free = spots.find((s) => trail.every((t) => Math.hypot(s[0] - t[0], s[1] - t[1]) > 45));
  return free ?? null;
}

export function place(value: number, axis: number[], size: number): number {
  const first = axis[0];
  const last = axis[axis.length - 1];
  return ((value - first) / (last - first)) * size;
}

/** Round values from low to high for an axis, at most about `n` of them. */
export function ticks(low: number, high: number, n = 4): number[] {
  if (!(high > low)) return [low];
  const rough = (high - low) / n;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((m) => m * power).find((s) => s >= rough) ?? rough;
  const found = [];
  for (let k = Math.ceil(low / step - 1e-9); k * step <= high + step * 1e-9; k++)
    found.push(Number((k * step).toPrecision(12)));
  return found;
}

/** base64 to the bytes of a 28 x 28 image. */
export const bytes = (text: string) => Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
