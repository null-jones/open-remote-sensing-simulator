/** The preview: four images of the set, with the labels that are chosen. */
import { useQuery } from '@tanstack/react-query';
import { useState } from 'react';

import { api, unwrap, type Schema } from '../api/client';
import { sunHigh } from './format';

export const FRAMES = 4;

type Chip = Schema<'ChipSummary'>;

const SPLITS: Record<string, string> = {
  train: 'Train',
  val: 'Val',
  test: 'Test',
  test_assets: 'New',
};

const pictures = import.meta.glob<string>('./pictures/*.webp', {
  eager: true,
  import: 'default',
});
/** The picture of a kind of scene. */
export const pictureOf = (kind: string) => pictures[`./pictures/${kind}.webp`];

export const pictureUrl = (job: string, chip: string, layer: string, size: number) =>
  `/api/v1/jobs/${job}/dataset/chips/${chip}/picture.png?layer=${layer}&size=${size}`;

type Drawn = { draw: readonly { title: string; value: string | number }[] };

export function captionOf(detail: Drawn | undefined, split: string) {
  const of = (title: string) => detail?.draw.find((d) => d.title === title)?.value;
  const [zenith, tilt, gsd] = [of('Sun zenith'), of('Off nadir'), of('Ground pixel')];
  return [
    typeof zenith === 'number' && `Sun ${sunHigh(zenith)}`,
    typeof tilt === 'number' && `Tilt ${Math.round(tilt)}°`,
    typeof gsd === 'number' && `${Math.round(gsd * 100)} cm`,
    SPLITS[split] ?? split,
  ]
    .filter(Boolean)
    .join(' · ');
}

function Frame(props: { job: string; chip: Chip; layer: string; number: number }) {
  const { job, chip } = props;
  const [asked, setAsked] = useState(false);
  const ask = () => setAsked(true);
  const detail = useQuery({
    queryKey: ['dataset-chip', job, chip.id],
    enabled: asked,
    staleTime: Infinity,
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/jobs/{job_id}/dataset/chips/{chip}', {
          params: { path: { job_id: job, chip: chip.id } },
        }),
      ),
  });
  const caption = captionOf(detail.data, chip.split);
  const name = `Preview image ${props.number}`;
  return (
    <button
      type="button"
      className="datasets-frame"
      data-ui-picture
      aria-label={`${name}: ${caption}`}
      onPointerEnter={ask}
      onFocus={ask}
      onClick={ask}
    >
      {chip.state === 'failed' ? (
        <span>Failed</span>
      ) : (
        <img src={pictureUrl(job, chip.id, props.layer, 512)} alt="" />
      )}
      <span className="datasets-caption" aria-hidden="true">
        {caption}
      </span>
    </button>
  );
}

export function Frames(props: {
  job?: string;
  chips: readonly Chip[];
  layer: string;
  /** A preview is being rendered. */
  working: boolean;
  /** The kind's picture, shown dimmed where the first image will come. */
  ghost?: string;
}) {
  return (
    <div className="datasets-room">
      <ul className="datasets-frames">
        {Array.from({ length: FRAMES }, (_, i) => {
          const chip = props.chips[i];
          return (
            <li key={chip && props.job ? `${props.job}/${chip.id}` : i}>
              {chip && props.job ? (
                <Frame job={props.job} chip={chip} layer={props.layer} number={i + 1} />
              ) : (
                <span
                  className="datasets-frame datasets-blank"
                  data-working={(props.working && i === props.chips.length) || undefined}
                >
                  {i === 0 && !props.chips.length && !props.working && props.ghost && (
                    <img className="datasets-ghost" src={props.ghost} alt="" />
                  )}
                </span>
              )}
            </li>
          );
        })}
      </ul>
    </div>
  );
}
