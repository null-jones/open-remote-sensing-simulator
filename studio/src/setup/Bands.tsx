import { useQuery } from '@tanstack/react-query';

import { api, unwrap } from '../api/client';
import { Info, Panel, Value } from '../ui';

const TICKS_NM = [500, 1000, 1500, 2000];

type Band = { id: string; center_nm: number; fwhm_nm: number };

/** Where the bands stand on a strip 1000 wide, and the wavelengths at its ends: the solar range,
 * widened for a sensor that goes beyond it. */
export function strip(bands: readonly Band[]) {
  const first = bands[0];
  const last = bands.at(-1);
  const from = Math.min(400, first ? first.center_nm - first.fwhm_nm : 400);
  const to = Math.max(2500, last ? last.center_nm + last.fwhm_nm : 2500);
  const x = (nm: number) => ((nm - from) / (to - from)) * 1000;
  const marks = bands.map((b) => ({
    id: b.id,
    x: x(b.center_nm - b.fwhm_nm / 2),
    width: Math.max((b.fwhm_nm / (to - from)) * 1000, 3),
  }));
  return { marks, x };
}

/** Every band of the run's sensor on one line of wavelengths. */
export function Bands({ slug, run, stamp }: { slug: string; run: string; stamp: string }) {
  const answer = useQuery({
    queryKey: ['run-bands', slug, run, stamp],
    placeholderData: (before) => before,
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/projects/{slug}/runs/{name}/bands', {
          params: { path: { slug, name: run } },
        }),
      ),
  });
  const bands = answer.data?.bands ?? [];
  const first = bands[0];
  const last = bands.at(-1);
  const { marks, x } = strip(bands);
  return (
    <Panel
      title="Bands"
      note={
        <Info title="Bands">
          <p>What the sensor records, by wavelength. Each mark is as wide as its band.</p>
          <p>They come with the sensor.</p>
        </Info>
      }
      end={<Value value={answer.data && bands.length} digits={0} />}
    >
      <div
        className="setup-bands"
        role="img"
        aria-label={
          first && last
            ? `${bands.length} bands from ${first.center_nm} to ${last.center_nm} nm`
            : 'Bands'
        }
      >
        <svg viewBox="0 0 1000 1" preserveAspectRatio="none" aria-hidden="true">
          {marks.map((m) => (
            <rect key={m.id} x={m.x} width={m.width} height="1" />
          ))}
        </svg>
        <span className="setup-ticks" aria-hidden="true">
          {TICKS_NM.map((nm) => (
            <span key={nm} style={{ left: `${x(nm) / 10}%` }}>
              {nm}
            </span>
          ))}
          <span className="setup-nm">nm</span>
        </span>
      </div>
    </Panel>
  );
}
