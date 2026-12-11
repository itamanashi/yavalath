import { barEdges } from '../train/barLayout';

export interface ResultBarPoint {
  x: number;
  blackRate: number;
  blueRate: number;
  drawRate: number;
}

interface StackedResultBarsProps {
  points: ResultBarPoint[];
  xMin: number;
  xMax: number;
  xTicks: Array<{ value: number; label: string }>;
  xMap?: (value: number) => number;
  emptyText: string;
  ariaLabel: string;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

export default function StackedResultBars({
  points,
  xMin,
  xMax,
  xTicks,
  xMap,
  emptyText,
  ariaLabel,
}: StackedResultBarsProps) {
  const spanX = Math.max(1, xMax - xMin);
  const px = (x: number) => {
    if (xMap) return clamp(xMap(x), 0, 100);
    return ((clamp(x, xMin, xMax) - xMin) / spanX) * 100;
  };
  const edges = barEdges(points.map((point) => px(point.x)));
  const hasData = points.length > 0;
  const verticalLines = xTicks.map((tick) => px(tick.value));

  return (
    <div className="live-chart result-bars">
      <div className="live-chart-y" aria-hidden="true">
        <span>100 %</span>
        <span>50 %</span>
        <span>0 %</span>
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
          </g>
          {points.map((point, index) => {
            const [left, right] = edges[index] ?? [px(point.x), px(point.x)];
            const width = Math.max(0.2, right - left);
            const blackHeight = point.blackRate * 100;
            const blueHeight = point.blueRate * 100;
            const drawHeight = Math.max(0, 100 - blackHeight - blueHeight);
            return (
              <g key={`${point.x}-${index}`} aria-hidden="true">
                <rect x={left} y={100 - blackHeight} width={width} height={blackHeight} fill="#1c1c1e" />
                <rect
                  x={left}
                  y={100 - blackHeight - drawHeight}
                  width={width}
                  height={drawHeight}
                  fill="#c7c7cc"
                />
                <rect x={left} y={0} width={width} height={blueHeight} fill="#0a84ff" />
              </g>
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
