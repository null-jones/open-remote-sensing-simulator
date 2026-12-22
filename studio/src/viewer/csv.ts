export interface Series {
  name: string;
  values: (number | null)[];
  std?: (number | null)[];
  count?: number[];
}

const cell = (v: string | number | null | undefined) => {
  if (v === null || v === undefined) return '';
  const text = String(v);
  return /[",\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
};

/** One row per band; an empty field is a missing value. */
export function toCsv(
  axis: { name: string; values: number[] },
  unit: string,
  series: Series[],
): string {
  const header = [axis.name];
  for (const s of series) {
    if (s.std)
      header.push(`${s.name} mean [${unit}]`, `${s.name} std [${unit}]`, `${s.name} pixels`);
    else header.push(`${s.name} [${unit}]`);
  }
  const rows = axis.values.map((x, i) => {
    const row: (number | null | undefined)[] = [x];
    for (const s of series) {
      row.push(s.values[i]);
      if (s.std) row.push(s.std[i], s.count?.[i]);
    }
    return row.map(cell).join(',');
  });
  return [header.map(cell).join(','), ...rows].join('\n') + '\n';
}
