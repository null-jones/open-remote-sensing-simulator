/** What a run's scene lacks, said once with one button: its material spectra, the sun and the
 * gases, its 3D models. */
import { MaterialsNotice } from '../components/MaterialsNotice';
import { Failure } from '../components/ui';
import { useExample } from '../components/useExample';
import { Button, Info } from '../ui';
import { wanted, type Provides } from './data';
import { useData } from './DataContext';
import { DataInfo, GetData } from './GetData';
import type { Needed } from './models';
import { SunAndGas } from './SunAndGas';

/** Said in one line, with the files behind the mark: no button can bring them. */
function Unknown({ paths }: { paths: readonly string[] }) {
  return (
    <>
      <span>Some 3D models cannot be fetched.</span>
      <span className="ui">
        <Info title="Missing files">
          {paths.map((path) => (
            <p key={path}>{path}</p>
          ))}
        </Info>
      </span>
    </>
  );
}

export function SceneNotice(props: { problem?: string | null; needed: Needed }) {
  const {
    problem,
    needed: { lacking, unknown },
  } = props;
  const items = useData().items;
  const example = useExample();
  if (!lacking)
    return (
      <>
        {problem ? <MaterialsNotice problem={problem} /> : <SunAndGas />}
        {unknown.length > 0 && (
          <div className="notice row" role="note" aria-label="Missing files">
            <Unknown paths={unknown} />
          </div>
        )}
      </>
    );
  const kinds: Provides[] = problem ? ['spectra', 'sun', 'gas'] : ['sun', 'gas'];
  const both = !!problem || wanted(items, kinds).length > 0;
  const asked = both ? kinds : [];
  return (
    <div className="notice row models-notice" role="note" aria-label={both ? 'Data' : '3D models'}>
      <span>{both ? 'This scene needs data.' : 'Some 3D models are not here.'}</span>
      <span className="ui ui-row data-actions">
        <GetData kinds={asked} lacking={lacking} />
        {problem && (
          <Button disabled={example.isPending} onClick={() => example.start('flatSite')}>
            Use the flat site
          </Button>
        )}
        <DataInfo kinds={asked} lacking={lacking} />
        {problem && !wanted(items, ['spectra']).length && (
          <Info title="Material spectra">
            <p>Here, {problem}.</p>
          </Info>
        )}
      </span>
      {unknown.length > 0 && <Unknown paths={unknown} />}
      {example.error && <Failure title="The example was not created." error={example.error} />}
    </div>
  );
}
