const NUMBER = new Intl.NumberFormat('fr-FR');

export interface TimeAxisTick {
  value: number;
  label: string;
}

export interface TimeAxis {
  map: (value: number) => number;
  ticks: TimeAxisTick[];
}

/**
 * Linear time axis: every game takes the same width, from game 0 to the
 * last game. The middle label marks half of the run.
 */
export function buildTimeAxis(maxGame: number): TimeAxis {
  const max = Math.max(1, maxGame);
  const map = (value: number): number =>
    (Math.min(max, Math.max(0, value)) / max) * 100;
  const middle = max / 2;

  return {
    map,
    ticks: [
      { value: 0, label: '0' },
      { value: middle, label: NUMBER.format(Math.round(middle)) },
      { value: max, label: NUMBER.format(max) },
    ],
  };
}
