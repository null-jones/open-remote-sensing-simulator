/** A typed time (UTC) or date as the documents hold it, or nothing if it is neither. */
export function readClock(text: string, type: 'time' | 'date'): string | undefined {
  if (type === 'date') return /^(19|2\d)\d\d-\d\d-\d\d$/.test(text) ? text : undefined;
  const [, hours, minutes] = /^\s*(\d{1,2})[:.h]?(\d\d)\s*$/.exec(text) ?? [];
  if (!hours || Number(hours) > 23 || Number(minutes) > 59) return undefined;
  return `${hours.padStart(2, '0')}:${minutes}`;
}
