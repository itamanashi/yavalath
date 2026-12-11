import { barEdges } from '../train/barLayout';

export interface EloBarPoint {
  x: number;
  elo: number;
  reference: number | null;
}

interface EloBarsProps {
  points: EloBarPoint[];
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
  yLabels: [string, string, string];
  xTicks: Array<{ value: number; label: string }>;
  xMap?: (value: number) => number;
  reference: number | null;
  emptyText: string;
  ariaLabel: string;
  className?: string;
}

const NUMBER = new Intl.NumberFormat('fr-FR');

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

export default function EloBars({
  points,
  xMin,
  xMax,
  yMin,
  yMax,
  yLabels,
  xTicks,
  xMap,
  reference,
  emptyText,
  ariaLabel,
  className = '',
}: EloBarsProps) {
  const spanX = Math.max(1, xMax - xMin);
  const spanY = Math.max(1e-9, yMax - yMin);
  const px = (x: number) => {
    if (xMap) return clamp(xMap(x), 0, 100);
    return ((clamp(x, xMin, xMax) - xMin) / spanX) * 100;
  };
  const py = (y: number) => 100 - ((clamp(y, yMin, yMax) - yMin) / spanY) * 100;
  const hasData = points.length > 0;
  const edges = barEdges(points.map((point) => px(point.x)));
  const verticalLines = xTicks.map((tick) => px(tick.value));

  return (
    <div className={`live-chart elo-bars ${className}`}>
      <div className="live-chart-y" aria-hidden="true">
        <span>{yLabels[0]}</span>
        <span>{yLabels[1]}</span>
        <span>{yLabels[2]}</span>
      </div>
      <div className="live-chart-plot">
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" role="img" aria-label={ariaLabel}>
          <g className="live-chart-grid" aria-hidden="true">
            <line x1="0" y1="25" x2="100" y2="25" vectorEffect="non-scaling-stroke" />
            <line x1="0" y1="50" x2="100" y2="50" vectorEffect="non-scaling-stroke" />
            <line x1="0" y1="75" x2="100" y2="75" vectorEffect="non-scaling-stroke" />
            {verticalLines.map((position, index) => (
              <line
                key={`v-${index}`}
                className="is-tick"
                x1={position}
                y1="0"
                x2={position}
                y2="100"
                vectorEffect="non-scaling-stroke"
              />
            ))}
            {hasData && reference !== null && (
              <line
                className="is-baseline"
                x1="0"
                y1={py(reference)}
                x2="100"
                y2={py(reference)}
                vectorEffect="non-scaling-stroke"
              />
            )}
          </g>
          {points.map((point, index) => {
            const y = py(point.elo);
            const height = Math.max(0.4, 100 - y);
            const [left, right] = edges[index] ?? [px(point.x), px(point.x)];
            const fill =
              reference === null
                ? '#6e56cf'
                : point.elo >= reference
                  ? '#15803d'
                  : '#b42318';
            return (
              <rect
                key={`${point.x}-${index}`}
                x={left}
                y={y}
                width={Math.max(0.2, right - left)}
                height={height}
                fill={fill}
                opacity={0.85}
                aria-hidden="true"
              >
                <title>
                  {`Partie ${NUMBER.format(point.x)} · Elo ${NUMBER.format(point.elo)}${
                    point.reference === null
                      ? ''
                      : ` · référence ${NUMBER.format(point.reference)}`
                  }`}
                </title>
              </rect>
            );
          })}
        </svg>
        {!hasData && <p className="live-chart-empty">{emptyText}</p>}
      </div>
      <div className="live-chart-x is-ticks" aria-hidden="true">
        {xTicks.map((tick, index) => (
          <span
            key={`${tick.value}-${index}`}
            className={
              index === 0
                ? 'is-start'
                : index === xTicks.length - 1
                  ? 'is-end'
                  : undefined
            }
            style={{ left: `${px(tick.value)}%` }}
          >
            {tick.label}
          </span>
        ))}
      </div>
    </div>
  );
}
