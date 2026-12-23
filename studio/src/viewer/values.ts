/** How single values are written. */
import type { Schema } from '../api/client';
import { materialName } from '../look/names';
import { format, unitLabel } from './math';

type Legend = Schema<'LabelLegend'>;

/** A mask value in words: its class name, or the number where it has none. */
export function classText(value: number | null | undefined, legend: Legend | undefined): string {
  if (value === undefined) return '…';
  if (value === null || value === legend?.nodata) return 'no data';
  const name = legend?.classes.find((c) => c.value === value)?.name;
  return name ? materialName(name) : String(value);
}

export function valueText(value: number | null, unit: string, kind: string): string {
  if (value === null) return 'no data';
  const label = unitLabel(unit, kind);
  return label === 'dimensionless' ? format(value) : `${format(value)} ${label}`;
}
