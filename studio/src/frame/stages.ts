/** The four stages and where each is. The addresses are those of the pages that came before. */
import { projectHref } from '../components/ui';
import type { Route } from '../lib/router';

export type StageId = 'setup' | 'simulate' | 'look' | 'datasets' | 'documents';

export const STAGE_NAMES: Record<StageId, string> = {
  setup: 'Set up',
  simulate: 'Simulate',
  look: 'Look',
  datasets: 'Datasets',
  documents: 'Documents',
};

const SECTIONS: Record<StageId, string> = {
  setup: 'view3d',
  simulate: 'runs',
  look: 'images',
  datasets: 'datasets',
  documents: 'documents',
};

export const stageHref = (slug: string, stage: StageId) => projectHref(slug, SECTIONS[stage]);

export function stageOf(route: Route): StageId | undefined {
  switch (route.page) {
    case 'view3d':
    case 'place':
      return 'setup';
    case 'runs':
      return 'simulate';
    case 'images':
      return 'look';
    case 'datasets':
      return 'datasets';
    case 'documents':
      return 'documents';
    default:
      return undefined;
  }
}
