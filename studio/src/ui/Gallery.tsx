import { useEffect, useState, type ReactNode } from 'react';

import { DocumentsIcon, LookIcon, PlayIcon, PlusIcon, SetUpIcon, SimulateIcon } from './icons';
import {
  Button,
  Cards,
  Caveats,
  createToasts,
  Dialog,
  IconButton,
  Info,
  Logo,
  Mark,
  NumberField,
  Panel,
  Progress,
  Readings,
  Segmented,
  Select,
  Slider,
  StageRail,
  Table,
  Toasts,
  Value,
  Wordmark,
} from './index';
import './gallery.css';

const store = createToasts();

/** Ground cut into pixels of a size, to stand in for a picture of a scene. */
function Pixels({ across }: { across: number }) {
  const cells = Array.from({ length: across * across }, (_, i) => (i * 7919 + across) % 5);
  return (
    <svg viewBox={`0 0 ${across} ${across}`} preserveAspectRatio="none" shapeRendering="crispEdges">
      {cells.map((c, i) => (
        <rect
          key={i}
          x={i % across}
          y={Math.floor(i / across)}
          width="1"
          height="1"
          fill={`hsl(0 0% ${28 + c * 9}%)`}
        />
      ))}
    </svg>
  );
}

const SENSORS = [
  { value: 'uav', name: 'Drone camera', figure: <Value value={8} unit="cm" />, across: 24 },
  { value: 'spectrometer', name: 'Spectrometer', figure: <Value value={1} unit="m" />, across: 12 },
  { value: 's2', name: 'Sentinel-2A', figure: <Value value={10} unit="m" />, across: 4 },
  { value: 'l8', name: 'Landsat 8', figure: <Value value={30} unit="m" />, across: 2 },
] as const;
type SensorId = (typeof SENSORS)[number]['value'];

// Apparent reflectance, in per cent, of three pixels of the car park run (640 by 480, 64 samples).
const PIXELS = [
  { id: 'White car paint', typed: true, percent: [48, 54, 57] },
  { id: 'Worn asphalt', typed: true, percent: [8.6, 11, 12] },
  { id: 'Lush grass', typed: false, percent: [2.9, 6.4, 4.7] },
];
const STAGES = ['Reading', 'Air', 'Scene', 'Light', 'Camera', 'Files'];
const COLOURS = {
  Surfaces: ['stage', 'well', 'bg', 'panel', 'raised', 'chosen'],
  'Lines and text': ['line', 'edge', 'muted', 'ink'],
  Meaning: ['accent', 'caution', 'bad', 'pin-1', 'pin-2', 'pin-3'],
};

function Part({ name, children }: { name: string; children: ReactNode }) {
  return (
    <section className="gallery-part" aria-label={name}>
      <h2>{name}</h2>
      {children}
    </section>
  );
}

/** Every part of the design system on one page, at /ui in development builds only. */
export function Gallery() {
  const [theme, setTheme] = useState<'dark' | 'light'>(() =>
    window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark',
  );
  const [stage, setStage] = useState<'setup' | 'simulate' | 'look'>('setup');
  const [sensor, setSensor] = useState<SensorId>('uav');
  const [air, setAir] = useState('clear');
  const [document_, setDocument] = useState('run');
  const [tilt, setTilt] = useState(12.5);
  const [latitude, setLatitude] = useState(51.5);
  const [grid, setGrid] = useState(false);
  const [asking, setAsking] = useState(false);

  useEffect(() => {
    document.documentElement.dataset['theme'] = theme;
    document.title = 'ORSS design system';
  }, [theme]);

  return (
    <div className="ui gallery">
      <StageRail
        top={<Logo stacked />}
        current={stage}
        onGo={setStage}
        stages={[
          { id: 'setup', label: 'Set up', icon: <SetUpIcon />, mark: 'changed', wideOnly: true },
          { id: 'simulate', label: 'Simulate', icon: <SimulateIcon />, reached: 1 },
          { id: 'look', label: 'Look', icon: <LookIcon />, reached: 0.4 },
        ]}
      >
        <IconButton label="Documents" icon={<DocumentsIcon />} />
      </StageRail>
      <main>
        <header>
          <h1>Design system</h1>
          <Segmented
            label="Theme"
            value={theme}
            onChange={setTheme}
            options={[
              { value: 'dark', label: 'Dark' },
              { value: 'light', label: 'Light' },
            ]}
          />
        </header>

        <Part name="Colour">
          {Object.entries(COLOURS).map(([group, names]) => (
            <ul key={group} className="gallery-colours" aria-label={group}>
              {names.map((n) => (
                <li key={n}>
                  <i style={{ background: `var(--ui-${n})` }} />
                  {n}
                </li>
              ))}
            </ul>
          ))}
        </Part>

        <Part name="Mark">
          <div className="gallery-row">
            <Mark size={64} />
            <Mark size={32} />
            <Mark size={16} />
            <Mark size={16} plain />
            <Wordmark height={28} />
            <Logo />
          </div>
        </Part>

        <Part name="Buttons">
          <div className="gallery-row">
            <Button kind="main" icon={<PlayIcon />}>
              Simulate
            </Button>
            <Button>Stop</Button>
            <Button kind="quiet">Quick look</Button>
            <Button pressed={grid} onClick={() => setGrid(!grid)}>
              Grid
            </Button>
            <IconButton label="Add a sensor" icon={<PlusIcon />} />
            <Button disabled>Stop</Button>
            <Button kind="main" disabled>
              Simulate
            </Button>
          </div>
        </Part>

        <Part name="Choices">
          <Cards
            label="Sensor"
            value={sensor}
            onChange={setSensor}
            cards={SENSORS.map(({ across, ...card }) => ({
              ...card,
              picture: <Pixels across={across} />,
            }))}
          />
          <div className="gallery-row">
            <Segmented
              label="Air"
              value={air}
              onChange={setAir}
              options={['Clear', 'Hazy', 'Winter', 'Tropics', 'None'].map((label) => ({
                value: label.toLowerCase(),
                label,
                disabled: label === 'Tropics',
              }))}
            />
            <Select
              label="Document"
              value={document_}
              onChange={setDocument}
              options={[
                { value: 'run', label: 'car_park.run' },
                { value: 'scene', label: 'car_park' },
                { value: 'sensor', label: 'uav' },
              ]}
            />
          </div>
        </Part>

        <Part name="Panels and notes">
          <div className="gallery-bench">
            <div className="gallery-picture" data-ui-picture>
              <Pixels across={16} />
            </div>
            <div className="gallery-side">
              <Panel
                title="View"
                note={
                  <Info title="View">
                    <p>How far the camera leans from straight down.</p>
                  </Info>
                }
              >
                <Slider
                  label="Tilt"
                  value={tilt}
                  onChange={setTilt}
                  min={0}
                  max={60}
                  step={0.5}
                  unit="°"
                />
                <NumberField
                  label="Latitude"
                  value={latitude}
                  onChange={setLatitude}
                  min={-90}
                  max={90}
                  step={0.1}
                  unit="° N"
                />
              </Panel>
              <Panel
                title="Caveats"
                end={
                  <Caveats
                    items={[
                      {
                        title: 'A synthetic sun',
                        severity: 'note',
                        detail: 'A smooth 5772 K black body, not a measured solar spectrum.',
                      },
                      {
                        title: 'Typed-in spectra',
                        severity: 'caution',
                        detail: 'Asphalt and car paint were typed in by hand, not measured.',
                      },
                    ]}
                  />
                }
              />
              <Panel title="Noise">
                <Readings
                  items={[
                    ['Paths', '6 / 64'],
                    ['Sun', <Value key="s" value={1.53} digits={1} unit="%" approx />],
                    ['Shadow', <Value key="d" value={null} unit="%" />],
                  ]}
                />
              </Panel>
            </div>
          </div>
        </Part>

        <Part name="Progress">
          <Progress label="Simulation" stages={STAGES} stage={3} done={0.46} />
          <Progress label="Unknown length" stages={STAGES} stage={1} />
          <Progress label="Done" stages={STAGES} stage={6} />
        </Part>

        <Part name="Table">
          <Table
            label="Reflectance of three pixels"
            rows={PIXELS}
            rowId={(r) => r.id}
            current="Lush grass"
            columns={[
              { id: 'material', name: 'Material', cell: (r) => r.id },
              ...[475, 560, 670].map((nm, i) => ({
                id: String(nm),
                name: String(nm),
                unit: 'nm',
                number: true,
                cell: (r: (typeof PIXELS)[number]) => (
                  <Value
                    value={r.percent[i]}
                    digits={(r.percent[i] ?? 0) < 10 ? 1 : 0}
                    unit="%"
                    approx={r.typed}
                  />
                ),
              })),
            ]}
          />
        </Part>

        <Part name="Messages">
          <div className="gallery-row">
            <Button onClick={() => store.show('Copied')}>Good news</Button>
            <Button
              onClick={() => store.show('The disk is full. Nothing was saved.', { bad: true })}
            >
              Bad news
            </Button>
            <Button onClick={() => setAsking(true)}>Question</Button>
          </div>
        </Part>
      </main>
      {asking && (
        <Dialog
          title="Stop this run?"
          onClose={() => setAsking(false)}
          actions={
            <>
              <Button data-autofocus onClick={() => setAsking(false)}>
                Keep running
              </Button>
              <Button
                onClick={() => {
                  setAsking(false);
                  store.show('Stopped');
                }}
              >
                Stop
              </Button>
            </>
          }
        >
          <div className="gallery-row" data-ui-about>
            <p>The picture so far is lost.</p>
            <Info title="Stopping">
              <p>No files are written before the last stage.</p>
            </Info>
          </div>
        </Dialog>
      )}
      <Toasts store={store} />
    </div>
  );
}
