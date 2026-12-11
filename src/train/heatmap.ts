import { BOARD_SIZE } from '../game/yavalath';

export interface CellStat {
  cell: number;
  moves: number;
  losses: number;
  /** Losing moves divided by moves played on the cell; null when never played. */
  rate: number | null;
}

type Rgb = readonly [number, number, number];

const RATE_RAMP: readonly Rgb[] = [
  [242, 244, 248],
  [246, 198, 184],
  [192, 57, 43],
];

const FREQUENCY_RAMP: readonly Rgb[] = [
  [242, 244, 248],
  [158, 201, 255],
  [10, 91, 211],
];

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(1, Math.max(0, value));
}

function mix(from: Rgb, to: Rgb, t: number): Rgb {
  return [
    Math.round(from[0] + (to[0] - from[0]) * t),
    Math.round(from[1] + (to[1] - from[1]) * t),
    Math.round(from[2] + (to[2] - from[2]) * t),
  ];
}

/** Colour of one cell: pale for a low value, strong for a high one. */
export function heatColor(value: number, mode: 'rate' | 'frequency'): string {
  const ramp = mode === 'rate' ? RATE_RAMP : FREQUENCY_RAMP;
  const scaled = clamp01(value) * (ramp.length - 1);
  const index = Math.min(ramp.length - 2, Math.floor(scaled));
  const [r, g, b] = mix(ramp[index], ramp[index + 1], scaled - index);
  return `rgb(${r} ${g} ${b})`;
}

/** One entry per board cell, in board order. */
export function buildCellStats(moves: number[], losses: number[]): CellStat[] {
  const stats: CellStat[] = [];
  for (let cell = 0; cell < BOARD_SIZE; cell += 1) {
    const played = Math.max(0, Math.floor(moves?.[cell] ?? 0));
    const lost = Math.min(played, Math.max(0, Math.floor(losses?.[cell] ?? 0)));
    stats.push({
      cell,
      moves: played,
      losses: lost,
      rate: played > 0 ? lost / played : null,
    });
  }
  return stats;
}

/** Worst cells by loss rate; cells with too few moves are left out. */
export function topLossCells(stats: CellStat[], count = 10, minMoves = 200): CellStat[] {
  return stats
    .filter((stat) => stat.rate !== null && stat.moves >= minMoves)
    .sort((left, right) => (right.rate as number) - (left.rate as number))
    .slice(0, count);
}
