import type { ReactNode } from 'react';

const icon = (path: ReactNode, box = 16) =>
  function Icon() {
    return (
      <svg className="ui-icon" viewBox={`0 0 ${box} ${box}`} aria-hidden="true">
        {path}
      </svg>
    );
  };

export const InfoIcon = icon(
  <>
    <circle cx="8" cy="8" r="6.5" />
    <path d="M8 7v4.500M8 4.300v1.500" />
  </>,
);
export const CautionIcon = icon(<path d="M8 1.800L15 14H1zM8 6v4M8 11.500v1.200" />);
export const StopIcon = icon(
  <path d="M5 1.500h6L14.500 5v6L11 14.500H5L1.500 11V5zM8 4.500v4.500M8 10.500v1.200" />,
);
export const TickIcon = icon(<path d="M2.500 8.500l3.500 3.500 7.500-8" />);
export const CloseIcon = icon(<path d="M3.500 3.500l9 9M12.500 3.500l-9 9" />);
export const DownIcon = icon(<path d="M3.500 6l4.500 4.500L12.500 6" />);
export const AdjustIcon = icon(
  <>
    <path d="M2 4.500h6M11 4.500h3M2 11.500h3M8 11.500h6" />
    <path d="M8 2.500h3v4H8zM5 9.500h3v4H5z" />
  </>,
);
export const RenameIcon = icon(<path d="M10.500 2.500l3 3L6 13l-3.500.500L3 10zM9 4l3 3" />);
export const DeleteIcon = icon(
  <path d="M3 4.500h10M6.500 4.500v-2h3v2M4.500 4.500l.700 9h5.600l.700-9M7 7v4M9 7v4" />,
);
export const PlusIcon = icon(<path d="M8 2.500v11M2.500 8h11" />);
export const ThemeIcon = icon(
  <>
    <circle cx="8" cy="8" r="5.500" />
    <path fill="currentColor" d="M8 2.500a5.500 5.500 0 010 11z" />
  </>,
);
export const SunIcon = icon(
  <>
    <circle cx="8" cy="8" r="3" />
    <path d="M8 1v2M8 13v2M1 8h2M13 8h2M3 3l1.500 1.500M11.500 11.500L13 13M13 3l-1.500 1.500M4.500 11.500L3 13" />
  </>,
);
export const PinIcon = icon(
  <>
    <path d="M8 14.500C5 11 3.500 8.500 3.500 6.300a4.500 4.500 0 019 0C12.500 8.500 11 11 8 14.500z" />
    <circle cx="8" cy="6.300" r="1.500" />
  </>,
);
export const PlayIcon = icon(<path fill="currentColor" stroke="none" d="M3.500 2l10 6-10 6z" />);
export const SetUpIcon = icon(
  <>
    <path d="M4 8h3M12 8h10M4 18h11M20 18h2" />
    <path d="M7 4.500h5v7H7zM15 14.500h5v7h-5z" />
  </>,
  26,
);
export const SimulateIcon = icon(<path d="M4 4l9 15 8-15M3 22h20" />, 26);
export const LookIcon = icon(<path d="M4 4h18v18H4zM13 1v8M13 17v8M1 13h8M17 13h8" />, 26);
export const DocumentsIcon = icon(
  <path d="M6.500 3h9l5 5v15h-14zM15.500 3v5h5M10 13h7M10 18h7" />,
  26,
);
export const DatasetsIcon = icon(<path d="M2 2h5v5H2zM9 2h5v5H9zM2 9h5v5H2zM9 9h5v5H9z" />);
