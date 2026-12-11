const NUMBER = new Intl.NumberFormat('fr-FR');

export interface TimeAxisTick {
  value: number;
  label: string;
}

export interface TimeAxis {
  map: (value: number) => number;
  ticks: TimeAxisTick[];
}

const BAND_STARTS = [0, 15, 50] as const;
/** Width used by the oldest, middle and newest third of the games. */
export const TIME_BAND_WIDTHS = [15, 35, 50] as const;
const BAND_WIDTHS: readonly [number, number, number] = TIME_BAND_WIDTHS;

/**
 * Warped time axis: the oldest third of the games takes 15% of the width,
 * the middle third 35%, and the newest third 50%. Every game since game 0
 * stays visible, but recent games are easier to read.
 */
export function buildTimeAxis(maxGame: number): TimeAxis {
  const max = Math.max(1, maxGame);

  if (maxGame < 4) {
    return {
      map: (value) => (Math.min(max, Math.max(0, value)) / max) * 100,
      ticks: [
        { value: 0, label: '0' },
        { value: max, label: NUMBER.format(max) },
      ],
    };
  }

  const cut1 = max / 3;
  const cut2 = (max * 2) / 3;

  const map = (value: number): number => {
    const clamped = Math.min(max, Math.max(0, value));
    if (clamped <= cut1) return (clamped / cut1) * BAND_WIDTHS[0];
    if (clamped <= cut2) {
      return BAND_STARTS[1] + ((clamped - cut1) / (cut2 - cut1)) * BAND_WIDTHS[1];
    }
    return BAND_STARTS[2] + ((clamped - cut2) / (max - cut2)) * BAND_WIDTHS[2];
  };

  return {
    map,
    ticks: [
      { value: 0, label: '0' },
      { value: cut1, label: NUMBER.format(Math.round(cut1)) },
      { value: cut2, label: NUMBER.format(Math.round(cut2)) },
      { value: max, label: NUMBER.format(max) },
    ],
  };
}
