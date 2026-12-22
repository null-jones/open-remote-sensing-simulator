/** The plan picture, as the service draws it, with zoom. Its content is not interpreted here. */
import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { useEffect, useState, type KeyboardEvent } from 'react';

import { failure, send } from '../api/client';
import { Failure, Loading } from '../components/ui';

const STEPS = [1, 1.5, 2, 3, 4, 6, 8];

export function PlanView(props: { slug: string; name: string; version: string; alt: string }) {
  const { slug, name, version } = props;
  const [step, setStep] = useState(0);
  const picture = useQuery({
    queryKey: ['plan', slug, name, version],
    staleTime: Infinity,
    placeholderData: keepPreviousData,
    queryFn: async ({ signal }) => {
      const at = [slug, 'runs', name].map(encodeURIComponent).join('/');
      const response = await send(`/api/v1/projects/${at}/plan.png?v=${version}`, { signal });
      if (!response.ok) throw await failure(response);
      return response.blob();
    },
  });
  const [url, setUrl] = useState<string>();
  useEffect(() => {
    if (!picture.data) return;
    const next = URL.createObjectURL(picture.data);
    setUrl(next);
    return () => URL.revokeObjectURL(next);
  }, [picture.data]);

  const zoom = (by: number) => setStep((s) => Math.min(STEPS.length - 1, Math.max(0, s + by)));
  const keys = (event: KeyboardEvent) => {
    if (event.key === '+' || event.key === '=') zoom(1);
    else if (event.key === '-') zoom(-1);
    else if (event.key === '0') setStep(0);
    else return;
    event.preventDefault();
  };
  const percent = `${STEPS[step]! * 100}%`;

  return (
    <div className="plan">
      <div className="plan-tools">
        <h3>Plan, seen from above</h3>
        <span className="spacer" />
        <button type="button" onClick={() => zoom(-1)} disabled={step === 0} aria-label="Zoom out">
          −
        </button>
        <span className="mono" role="status" aria-label="Plan zoom">
          {percent}
        </span>
        <button
          type="button"
          onClick={() => zoom(1)}
          disabled={step === STEPS.length - 1}
          aria-label="Zoom in"
        >
          +
        </button>
        <button type="button" onClick={() => setStep(0)}>
          Fit
        </button>
      </div>
      {picture.error && <Failure error={picture.error} retry={() => void picture.refetch()} />}
      {!url && !picture.error && <Loading what="the plan" />}
      {url && (
        <div
          className="plan-scroll"
          tabIndex={0}
          role="group"
          aria-label="Plan picture. Plus and minus zoom, 0 fits, arrow keys scroll."
          onKeyDown={keys}
        >
          <img src={url} alt={props.alt} style={{ width: percent }} />
        </div>
      )}
    </div>
  );
}
