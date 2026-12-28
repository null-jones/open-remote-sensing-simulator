/** One name for each run and each picture of a project, the same wherever it is listed. */
import type { Schema } from '../api/client';
import { jobOf } from './jobs';
import { namesOf, type Named } from './names';

type Job = Schema<'JobStatus'>;
type Product = Schema<'ProductSummary'>;

/** A run without a picture has only the document's name; the shipped camera is called as its
 * pictures call it. */
const SHIPPED: Record<string, string> = { uav_multispectral: 'Drone' };

const said = (name: string) => {
  if (name in SHIPPED) return SHIPPED[name]!;
  const text = name.replaceAll('_', ' ');
  return text.charAt(0).toUpperCase() + text.slice(1);
};

const ofProduct = (p: Product) => ({
  scene: p.scene,
  sensor: p.sensor,
  air: p.air,
  sunDeg: p.sun_elevation_deg,
  time: p.time_utc,
  quick: p.quick,
  altitudeM: p.altitude_m,
  tiltDeg: p.view_zenith_deg,
  azimuthDeg: p.view_azimuth_deg,
});

/** Names by job id and by product id; a run and its picture have the same one. */
export function runNames(jobs: readonly Job[], products: readonly Product[]): Map<string, string> {
  const taken = new Set<string>();
  const inputOf = (job: Job, kind: string) => job.inputs.find((i) => i.kind === kind)?.name;
  // The title of a scene, as the pictures of it have it.
  const titles = new Map<string, string>();
  for (const job of jobs) {
    const title = products.find((p) => p.scene && jobOf([job], p.path))?.scene;
    const document = inputOf(job, 'scene');
    if (title && document) titles.set(document, title);
  }
  const of: { ids: string[]; named: Named }[] = jobs.map((job) => {
    const made = products.filter((p) => jobOf([job], p.path));
    made.forEach((p) => taken.add(p.product_id));
    const picture = made.find((p) => !p.problem);
    const input = (kind: string) => inputOf(job, kind);
    const scene = input('scene');
    const sensor = input('sensor');
    return {
      ids: [job.job_id, ...made.map((p) => p.product_id)],
      named: {
        key: job.job_id,
        at: job.submitted_utc,
        label: job.label,
        ...(picture?.sensor
          ? ofProduct(picture)
          : {
              scene: picture?.scene ?? (scene && (titles.get(scene) ?? said(scene))),
              sensor: sensor ? said(sensor) : said(input('run') ?? job.operation),
            }),
      },
    };
  });
  for (const p of products)
    if (!taken.has(p.product_id))
      of.push({
        ids: [p.product_id],
        named: {
          key: p.product_id,
          at: '',
          ...ofProduct(p),
          sensor: p.sensor ?? p.path.replace('outputs/', ''),
        },
      });
  const names = namesOf(of.map((o) => o.named));
  return new Map(of.flatMap((o) => o.ids.map((id) => [id, names.get(o.named.key)!] as const)));
}
