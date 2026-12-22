/** What each part says to a browser and to a screen reader. How the parts behave under a pointer
 * and a keyboard is tested in a real browser: e2e/gallery.spec.ts. */
import type { ReactElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import {
  Button,
  Cards,
  Caveats,
  createToasts,
  Dialog,
  IconButton,
  Info,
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
  worst,
  Wordmark,
} from './index';

const html = (element: ReactElement) => renderToStaticMarkup(element);
const text = (element: ReactElement) => html(element).replace(/<[^>]*>/g, '');
const nothing = () => undefined;

describe('Button', () => {
  it('does not submit a form unless told to', () => {
    expect(html(<Button>Stop</Button>)).toContain('type="button"');
    expect(html(<Button submit>Save</Button>)).toContain('type="submit"');
  });
  it('says whether a switch is on, and only then', () => {
    expect(html(<Button pressed={false}>Grid</Button>)).toContain('aria-pressed="false"');
    expect(html(<Button>Grid</Button>)).not.toContain('aria-pressed');
  });
  it('gives an icon alone a name', () =>
    expect(html(<IconButton label="Close" icon={<Mark />} />)).toContain('aria-label="Close"'));
});

describe('choices', () => {
  const options = [
    { value: 'a', label: 'Clear' },
    { value: 'b', label: 'Hazy', disabled: true },
  ];
  it('Segmented is a named group of radio buttons with one chosen', () => {
    const out = html(<Segmented label="Air" value="a" onChange={nothing} options={options} />);
    expect(out).toMatch(/<fieldset[^>]*><legend[^>]*>Air<\/legend>/);
    expect(out.match(/type="radio"/g)).toHaveLength(2);
    expect(out.match(/checked=""/g)).toHaveLength(1);
    expect(out.match(/disabled=""/g)).toHaveLength(1);
  });
  it('two groups on a page do not share a name', () => {
    const one = <Segmented label="Air" value="a" onChange={nothing} options={options} />;
    const out = html(
      <>
        {one}
        {one}
      </>,
    );
    expect(new Set([...out.matchAll(/ name="([^"]+)"/g)].map((m) => m[1])).size).toBe(2);
  });
  it('Cards show a name and a figure', () => {
    const cards = [{ value: 's2', name: 'Sentinel-2A', figure: '10 m', picture: <i /> }];
    const out = html(<Cards label="Sensor" value="s2" onChange={nothing} cards={cards} />);
    expect(out).toContain('<b>Sentinel-2A</b>');
    expect(out).toContain('10 m');
    expect(out).toContain('checked=""');
  });
  it('Select is tied to its label, also when that is hidden', () => {
    const out = html(
      <Select label="File" hideLabel value="a" onChange={nothing} options={options} />,
    );
    const id = /<label for="([^"]+)" class="ui-sr">File/.exec(out)?.[1];
    expect(id).toBeTruthy();
    expect(out).toContain(`<select id="${id}"`);
  });
});

describe('Slider and NumberField', () => {
  const limits = { min: 0, max: 60, step: 0.5, onChange: nothing };
  it('show the value with its unit in both controls', () => {
    const out = html(<Slider label="Tilt" value={12.5} unit="°" {...limits} />);
    expect(out).toContain('aria-valuetext="12.5°"');
    expect(out).toMatch(/inputMode="decimal"[^>]*value="12.5"/i);
    expect(out).toContain('Tilt, exact');
  });
  it('keep all digits of a value that was typed between two steps', () =>
    expect(html(<NumberField label="Tilt" value={12.345} {...limits} />)).toContain(
      'value="12.345"',
    ));
});

describe('Info and Caveats', () => {
  it('Info is a closed button that says what it is about', () => {
    const out = html(<Info title="Noise">The grain.</Info>);
    expect(out).toContain('aria-label="About Noise"');
    expect(out).toContain('aria-expanded="false"');
    expect(out).not.toContain('The grain.');
  });
  const items = [
    { title: 'A', severity: 'note', detail: '' },
    { title: 'B', severity: 'bad', detail: '' },
    { title: 'C', severity: 'caution', detail: '' },
  ] as const;
  it('Caveats show the count and say the worst in words', () => {
    const out = html(<Caveats items={items} />);
    expect(out).toContain('aria-label="3 caveats, worst: problem"');
    expect(text(<Caveats items={items} />)).toBe('3');
    expect(html(<Caveats items={items.slice(0, 1)} />)).toContain('"1 caveat, worst: note"');
  });
  it('Caveats are absent when there are none', () => expect(html(<Caveats items={[]} />)).toBe(''));
  it('worst', () => {
    expect(worst([])).toBe('note');
    expect(worst(items.slice(2))).toBe('caution');
  });
});

describe('Value and Readings', () => {
  it('ties the unit to the number', () =>
    expect(text(<Value value={10} unit="m" />)).toBe('10\u202fm'));
  it('says "about" aloud where the eye sees ≈', () =>
    expect(text(<Value value={1.53} digits={1} unit="%" approx />)).toBe('≈about 1.5\u202f%'));
  it('shows no unit and no ≈ for a missing value', () =>
    expect(text(<Value value={NaN} unit="%" approx />)).toBe('–no value'));
  it('Readings pair names and values', () =>
    expect(html(<Readings items={[['Paths', '6 / 64']]} />)).toBe(
      '<dl class="ui-readings"><dt>Paths</dt><dd>6 / 64</dd></dl>',
    ));
});

it('Panel is named by its title and is what its notes are about', () => {
  const out = html(<Panel title="Light" end="3" />);
  const id = /aria-labelledby="([^"]+)"/.exec(out)?.[1];
  expect(out).toContain(`<h2 id="${id}">Light</h2>`);
  expect(out).toContain('data-ui-about="true"');
});

it('StageRail marks where you are and shows a word for what changed', () => {
  const out = html(
    <StageRail
      current="look"
      onGo={nothing}
      stages={[
        { id: 'setup', label: 'Set up', icon: null, mark: 'changed', wideOnly: true },
        { id: 'look', label: 'Look', icon: null, reached: 0.4 },
      ]}
    />,
  );
  expect(out.match(/aria-current="step"/g)).toHaveLength(1);
  expect(out).toMatch(/aria-current="step"[^>]*>Look/);
  expect(out).toContain('changed');
  expect(out).toContain('--reached:0.4');
});

it('StageRail makes links of stages with an address, and reads out what the line shows', () => {
  const out = html(
    <StageRail
      current="look"
      onGo={nothing}
      stages={[
        { id: 'look', label: 'Look', icon: null, href: '/p/a/images', says: 'has an image' },
      ]}
    />,
  );
  const id = /aria-describedby="([^"]+)"/.exec(out)?.[1];
  expect(out).toMatch(/<a href="\/p\/a\/images" aria-current="page"/);
  expect(out).toContain(`<span class="ui-sr" id="${id}">has an image</span>`);
});

describe('Progress', () => {
  const bar = (stage: number, done?: number) =>
    html(<Progress label="Run" stages={['Air', 'Light']} stage={stage} done={done} />);
  it('counts the stages before this one and the part of this one', () => {
    expect(bar(1, 0.5)).toContain('aria-valuenow="75"');
    expect(bar(1, 0.5)).toContain('aria-valuetext="Light, 75 %"');
  });
  it('is never full before the end', () => {
    expect(bar(1, 0.999)).toContain('aria-valuenow="99"');
    expect(bar(2)).toContain('aria-valuenow="100"');
    expect(bar(2)).toContain('Finished');
  });
  it('keeps to its limits', () => expect(bar(0, -3)).toContain('aria-valuenow="0"'));
  it('shows when it cannot tell', () => expect(bar(0)).toContain('data-unknown'));
});

describe('Table', () => {
  const columns = [
    { id: 'n', name: 'Material', cell: (r: { n: string; v: number }) => r.n },
    { id: 'v', name: '560', unit: 'nm', number: true, cell: (r: { v: number }) => r.v },
  ];
  const table = (rows: { n: string; v: number }[]) =>
    html(<Table label="Pixels" columns={columns} rows={rows} rowId={(r) => r.n} current="Soil" />);
  it('has headings for columns and rows, and a name', () => {
    const out = table([{ n: 'Soil', v: 6.4 }]);
    expect(out).toContain('>Pixels</caption>');
    expect(out.match(/scope="col"/g)).toHaveLength(2);
    expect(out).toContain('<th scope="row">Soil</th>');
    expect(out).toContain('<tr aria-current="true">');
  });
  it('says so when it is empty', () => expect(table([])).toContain('Nothing yet'));
});

describe('toasts', () => {
  beforeEach(() => void vi.useFakeTimers());
  afterEach(() => void vi.useRealTimers());
  const texts = (store: ReturnType<typeof createToasts>) => store.get().map((t) => t.text);

  it('good news leaves by itself, bad news stays until it is closed', () => {
    const store = createToasts();
    store.show('Copied');
    const bad = store.show('The disk is full', { bad: true });
    vi.advanceTimersByTime(5_999);
    expect(texts(store)).toEqual(['Copied', 'The disk is full']);
    vi.advanceTimersByTime(1);
    expect(texts(store)).toEqual(['The disk is full']);
    vi.advanceTimersByTime(3_600_000);
    expect(texts(store)).toEqual(['The disk is full']);
    store.close(bad);
    expect(texts(store)).toEqual([]);
  });
  it('nothing leaves while it is being read', () => {
    const store = createToasts();
    store.show('Copied');
    store.hold(true);
    store.show('Saved');
    vi.advanceTimersByTime(60_000);
    expect(texts(store)).toEqual(['Copied', 'Saved']);
    store.hold(false);
    vi.advanceTimersByTime(6_000);
    expect(texts(store)).toEqual([]);
  });
  it('shows at most three, and the same news once', () => {
    const store = createToasts();
    for (const t of ['a', 'b', 'b', 'c', 'd']) store.show(t);
    expect(texts(store)).toEqual(['b', 'c', 'd']);
  });
  it('are read aloud and can be dismissed', () => {
    const store = createToasts();
    store.show('Copied');
    const out = html(<Toasts store={store} />);
    expect(out).toContain('role="status"');
    expect(out).toContain('aria-label="Dismiss"');
  });
});

it('Dialog is named by its title and can be closed', () => {
  const out = html(<Dialog title="Stop this run?" onClose={nothing} actions={<b>Stop</b>} />);
  const id = /<dialog[^>]*aria-labelledby="([^"]+)"/.exec(out)?.[1];
  expect(out).toContain(`<h2 id="${id}">Stop this run?</h2>`);
  expect(out).toContain('aria-label="Close"');
});

it('Mark can be drawn in one colour; Wordmark has a name', () => {
  expect(html(<Mark />)).toContain('var(--ui-accent)');
  expect(html(<Mark plain />)).not.toContain('var(');
  expect(html(<Wordmark />)).toContain('aria-label="ORSS"');
});
