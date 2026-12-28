import { useQuery } from '@tanstack/react-query';

import { POLL } from '../lib/poll';
import { api, unwrap } from '../api/client';
import { Empty, Failure, Link, Loading, projectHref } from '../components/ui';
import { useJobs } from '../lib/jobs';
import { ACTIVE } from '../lib/states';
import { Compare } from '../look/Compare';
import { Look } from '../look/Look';
import { markOpened } from '../simulate/opened';

export function Images(props: { slug: string; product?: string; against?: string }) {
  const { slug, product, against } = props;
  const products = useQuery({
    queryKey: ['products', slug],
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/products', {
          params: { path: { slug }, query: { limit: 1000 } },
        }),
      ),
    meta: POLL,
  });
  const jobs = useJobs(slug).data?.jobs ?? [];
  const running = jobs.some((j) => ACTIVE.has(j.state)) && (
    <div className="banner" role="status">
      <span>A run is in progress.</span>
      <Link to={projectHref(slug, 'runs')}>Show it</Link>
    </div>
  );
  const list = products.data?.products ?? [];
  const chosen = list.find((p) => p.product_id === product) ?? list.find((p) => !p.problem);

  if (products.isPending)
    return (
      <div className="page">
        <Loading what="images" />
      </div>
    );
  if (products.error && !products.data)
    return (
      <div className="page">
        <Failure error={products.error} retry={() => void products.refetch()} />
      </div>
    );
  if (list.length === 0)
    return (
      <div className="page">
        {running}
        <Empty title="No images yet">
          <p>
            Images written by runs into this project’s <code>outputs</code> folder appear here by
            themselves.
          </p>
          <p>
            <Link to={projectHref(slug, 'runs')}>Go to runs</Link>
          </p>
        </Empty>
      </div>
    );
  if (product && !list.some((p) => p.product_id === product))
    return (
      <div className="page">
        <div className="notice">
          There is no image <code>{product}</code> in this project.{' '}
          <Link to={projectHref(slug, 'images')}>Show the others</Link>
        </div>
      </div>
    );
  if (!chosen || chosen.problem)
    return (
      <div className="page">
        <div className="notice error">
          <strong>{chosen?.path ?? 'No image'} cannot be read.</strong>
          <p>{chosen?.problem ?? list[0]?.problem}</p>
        </div>
        <ul>
          {list.map((p) => (
            <li key={p.product_id}>
              <Link to={projectHref(slug, 'images', p.product_id)}>{p.path}</Link>
            </li>
          ))}
        </ul>
      </div>
    );
  const second = list.find((p) => p.product_id === against && !p.problem);
  if (against && second && second !== chosen)
    return (
      <>
        {running}
        <Compare slug={slug} products={list} a={chosen.product_id} b={second.product_id} />
      </>
    );
  return (
    <>
      {running}
      {/* Simulate offers full quality first once the quick picture has been looked at. */}
      <Look
        key={chosen.product_id}
        slug={slug}
        products={list}
        id={chosen.product_id}
        onShown={() => markOpened(slug, chosen.product_id)}
      />
    </>
  );
}
