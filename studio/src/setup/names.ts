/** The titles of the scene and the sensor a run names, from their documents' own names. */
import { useQuery } from '@tanstack/react-query';

import { api, unwrap } from '../api/client';
import { useStored } from './documents';

type Named = { metadata?: { name?: string | null } | null };

export const fileStem = (path: string) => path.replace(/^.*\/|\.yaml$/g, '');

/** A scene's name up to what qualifies it: "Car park, measured surroundings" is "Car park". */
export const sceneTitle = (name: string) => name.split(/,| \(/)[0]!.trim();

/** A sensor's name without what is in brackets. */
export const sensorTitle = (name: string) => name.replace(/\s*\(.*\)\s*$/, '').trim();

export function useSensorTitle(
  slug: string,
  sensor: { preset?: string | null; path?: string | null } | undefined,
): { title: string; file: string } | undefined {
  const file = sensor?.path ? fileStem(sensor.path) : undefined;
  const document = useStored(slug, 'sensor', file);
  const preset = sensor?.preset ?? undefined;
  const shipped = useQuery({
    queryKey: ['preset', 'sensor', preset],
    enabled: !!preset,
    staleTime: Infinity,
    queryFn: () =>
      unwrap(
        api.GET('/api/v1/presets/{kind}/{preset_id}', {
          params: { path: { kind: 'sensor', preset_id: preset! } },
        }),
      ),
  });
  const id = preset ?? file;
  if (id === undefined) return undefined;
  const name = preset
    ? shipped.data?.text.match(/^ {2}name: (.+)$/m)?.[1]
    : (document.data?.data as Named | undefined)?.metadata?.name;
  return { title: name ? sensorTitle(name) : id, file: id };
}
