export function Diff({ text, label }: { text: string; label: string }) {
  const lines = text.split('\n').filter((l) => !l.startsWith('---') && !l.startsWith('+++'));
  return (
    <pre className="diff" aria-label={label} tabIndex={0}>
      {lines.map((line, i) => (
        <span
          key={i}
          className={
            line.startsWith('+')
              ? 'add'
              : line.startsWith('-')
                ? 'del'
                : line.startsWith('@@')
                  ? 'at'
                  : undefined
          }
        >
          {line || ' '}
          {'\n'}
        </span>
      ))}
    </pre>
  );
}
