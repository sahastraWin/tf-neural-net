import { DATASET, moment, percent, title } from "@/lib/format";
import type { Summary } from "@/lib/types";

/** Runs by dataset, in a native select so that it works with any keyboard or phone. */
export function RunPicker({
  runs,
  value,
  onChange,
}: {
  runs: Summary[];
  value: string;
  onChange: (id: string) => void;
}) {
  return (
    <label className="flex w-full items-center gap-3 sm:w-auto">
      <span className="text-muted-foreground">Network</span>
      <select
        className="field min-w-0 font-medium sm:w-auto"
        value={value}
        onChange={(e) => onChange(e.target.value)}
      >
        {(["mnist", "fashion_mnist"] as const).map((dataset) => {
          const group = runs.filter((r) => r.config.dataset === dataset);
          return (
            group.length > 0 && (
              <optgroup key={dataset} label={DATASET[dataset]}>
                {group.map((r) => (
                  <option key={r.id} value={r.id}>
                    {title(r.config.name)}, {DATASET[dataset]}, {percent(r.test.accuracy)}
                    {!r.pretrained && `, ${moment(r.created_at)}`}
                  </option>
                ))}
              </optgroup>
            )
          );
        })}
      </select>
    </label>
  );
}
