// The last picture a simulation of this run produced, to compare the preview with.
import { useQuery } from '@tanstack/react-query';

import { POLL } from '../lib/poll';
import { api, unwrap } from '../api/client';
import { Link, projectHref, when } from '../components/ui';
import { imageUrl } from '../viewer/layers';
import { quicklookOf } from '../viewer/useDisplay';

export function Simulated({ slug, run }: { slug: string; run: string }) {
  const found = useQuery({
    queryKey: ['simulated', slug, run],
    meta: POLL,
    queryFn: async () => {
      const jobs = await unwrap(
        api.GET('/api/v1/projects/{slug}/jobs', {
          params: { path: { slug }, query: { limit: 200 } },
        }),
      );
      const products = await unwrap(
        api.GET('/api/v1/projects/{slug}/products', {
          params: { path: { slug }, query: { limit: 1000 } },
        }),
      );
      // Jobs are listed newest first.
      for (const job of jobs.jobs) {
        if (job.state !== 'succeeded') continue;
        if (!job.inputs.some((i) => i.kind === 'run' && i.name === run)) continue;
        const product = products.products.find(
          (p) => p.product_id.startsWith(`${job.job_id}~`) && !p.problem && !p.partial,
        );
        if (!product) continue;
        const layer =
          product.layers.find((l) => l === 'radiance') ??
          product.layers.find((l) => l === 'reflectance') ??
          product.layers[0];
        if (!layer) continue;
        // The radiance is drawn with the stretch of the run's quicklook.png, as Images does.
        const detail = await unwrap(
          api.GET('/api/v1/projects/{slug}/products/{product_id}', {
            params: { path: { slug, product_id: product.product_id } },
          }),
        );
        const quicklook = layer === 'radiance' ? quicklookOf(detail) : undefined;
        return { product, layer, quicklook, finished: job.finished_utc };
      }
      return null;
    },
  });
  const last = found.data;
  return (
    <section aria-label="Last simulated picture">
      <h2>Last simulated picture</h2>
      {!last ? (
        <p className="small muted">
          {found.isPending ? 'Looking…' : `This run has not produced a picture yet.`}
        </p>
      ) : (
        <>
          <img
            className="view3d-simulated"
            alt={`Simulated ${last.layer} of run ${run}`}
            src={imageUrl(slug, last.product.product_id, last.layer, 'image.png', {
              band: last.quicklook?.bands,
              lo: last.quicklook?.radiance_white_w_m2_sr_nm.map(() => 0),
              hi: last.quicklook?.radiance_white_w_m2_sr_nm,
              gamma: last.quicklook?.gamma,
              max_dim: 512,
            })}
          />
          <p className="small muted">
            {last.finished && <>Made {when(last.finished)}. </>}The document may have changed since.{' '}
            <Link to={projectHref(slug, 'images', last.product.product_id)}>Open in Images</Link>
          </p>
        </>
      )}
    </section>
  );
}
