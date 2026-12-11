import { useMemo, useState } from 'react';
import { CELLS, RADIUS } from '../game/yavalath';
import { buildCellStats, heatColor, type CellStat } from '../train/heatmap';

type Mode = 'rate' | 'frequency';

const SHRINK = 0.955;
const PAD = 0.62;
const VIEW_WIDTH = 2 * (Math.sqrt(3) * RADIUS + Math.sqrt(3) / 2) + PAD * 2;
const VIEW_HEIGHT = 2 * (1.5 * RADIUS + 1) + PAD * 2;
const VIEW_BOX = `${-VIEW_WIDTH / 2} ${-VIEW_HEIGHT / 2} ${VIEW_WIDTH} ${VIEW_HEIGHT}`;

const HEX_POINTS = new Map<number, string>();

for (const cell of CELLS) {
  const points: string[] = [];
  for (let side = 0; side < 6; side += 1) {
    const angle = ((60 * side - 90) * Math.PI) / 180;
    points.push(
      `${(cell.x + Math.cos(angle) * SHRINK).toFixed(4)},${(cell.y + Math.sin(angle) * SHRINK).toFixed(4)}`,
    );
  }
  HEX_POINTS.set(cell.index, points.join(' '));
}

const NUMBER = new Intl.NumberFormat('fr-FR');
const PERCENT = new Intl.NumberFormat('fr-FR', {
  style: 'percent',
  maximumFractionDigits: 1,
});

interface CellHeatmapProps {
  moves: number[];
  losses: number[];
}

export default function CellHeatmap({ moves, losses }: CellHeatmapProps) {
  const [mode, setMode] = useState<Mode>('rate');
  const stats = useMemo(() => buildCellStats(moves, losses), [moves, losses]);
  const totalMoves = stats.reduce((sum, stat) => sum + stat.moves, 0);
  const totalLosses = stats.reduce((sum, stat) => sum + stat.losses, 0);
  const maxRate = stats.reduce((max, stat) => Math.max(max, stat.rate ?? 0), 0);
  const maxMoves = stats.reduce((max, stat) => Math.max(max, stat.moves), 0);
  const worst = stats.reduce<CellStat | null>((best, stat) => {
    if (stat.rate === null) return best;
    if (best === null || (best.rate ?? 0) < stat.rate) return stat;
    return best;
  }, null);

  if (totalMoves === 0) {
    return (
      <div className="cell-heatmap">
        <p className="heatmap-empty">
          La carte se remplit avec les prochaines parties. Elle montre où le réseau perd par un
          coup de 3.
        </p>
      </div>
    );
  }

  const legendMin = mode === 'rate' ? '0 %' : '0';
  const legendMax = mode === 'rate' ? PERCENT.format(maxRate) : NUMBER.format(maxMoves);
  const summary =
    mode === 'rate'
      ? `Carte des 61 cases. Taux de perte par case, du plus clair au plus rouge. Taux global ${PERCENT.format(
          totalLosses / totalMoves,
        )}.${worst ? ` Case la plus rouge : case ${worst.cell + 1}, ${PERCENT.format(worst.rate ?? 0)}.` : ''}`
      : `Carte des 61 cases. Nombre de coups joués par case, du plus clair au plus bleu. ${NUMBER.format(
          totalMoves,
        )} coups au total.`;

  return (
    <div className="cell-heatmap">
      <div className="heatmap-modes" role="group" aria-label="Affichage de la carte">
        <button type="button" aria-pressed={mode === 'rate'} onClick={() => setMode('rate')}>
          Taux de perte
        </button>
        <button
          type="button"
          aria-pressed={mode === 'frequency'}
          onClick={() => setMode('frequency')}
        >
          Fréquence des coups
        </button>
      </div>

      <svg className="heatmap-board" viewBox={VIEW_BOX} role="img" aria-label={summary}>
        {CELLS.map((cell) => {
          const stat = stats[cell.index];
          const value =
            mode === 'rate'
              ? (stat.rate ?? 0) / Math.max(maxRate, 1e-9)
              : stat.moves / Math.max(maxMoves, 1);
          const title =
            mode === 'rate'
              ? `Case ${cell.index + 1} · ${NUMBER.format(stat.moves)} coups · ${NUMBER.format(
                  stat.losses,
                )} pertes · ${stat.rate === null ? '—' : PERCENT.format(stat.rate)}`
              : `Case ${cell.index + 1} · ${NUMBER.format(stat.moves)} coups · ${PERCENT.format(
                  stat.moves / totalMoves,
                )}`;

          return (
            <g key={cell.index} className="heat-cell">
              <title>{title}</title>
              <polygon points={HEX_POINTS.get(cell.index) ?? ''} fill={heatColor(value, mode)} />
            </g>
          );
        })}
      </svg>

      <div className="heatmap-legend">
        <span>{legendMin}</span>
        <span
          className="heatmap-ramp"
          style={{
            background: `linear-gradient(90deg, ${heatColor(0, mode)}, ${heatColor(
              0.5,
              mode,
            )}, ${heatColor(1, mode)})`,
          }}
          aria-hidden="true"
        />
        <span>{legendMax}</span>
      </div>
      <p className="heatmap-note">
        {mode === 'rate'
          ? 'Rouge foncé : la case perd souvent. Survolez une case pour voir ses chiffres.'
          : 'Bleu foncé : la case est jouée souvent. Survolez une case pour voir ses chiffres.'}
      </p>
    </div>
  );
}
