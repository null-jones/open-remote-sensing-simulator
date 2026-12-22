import type { ComponentProps, ReactNode } from 'react';

type Props = Omit<ComponentProps<'button'>, 'type'> & {
  /** `main` is the one next step; a screen has at most one. `quiet` is for what is seldom used. */
  kind?: 'main' | 'plain' | 'quiet';
  icon?: ReactNode;
  wide?: boolean;
  /** Makes it a switch that stays on or off. */
  pressed?: boolean;
  submit?: boolean;
};

export function Button({ kind = 'plain', icon, wide, pressed, submit, children, ...rest }: Props) {
  return (
    <button
      {...rest}
      type={submit ? 'submit' : 'button'}
      className="ui-button"
      data-kind={kind}
      data-wide={wide || undefined}
      aria-pressed={pressed}
    >
      {icon}
      {children}
    </button>
  );
}

/** Only an icon to see; the label is read aloud and shown on hover. */
export function IconButton({
  label,
  icon,
  ...rest
}: Omit<Props, 'kind' | 'wide' | 'children'> & { label: string; icon: ReactNode }) {
  return (
    <Button {...rest} kind="quiet" aria-label={label} title={label} data-icon-only>
      {icon}
    </Button>
  );
}
