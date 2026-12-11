export interface ChartSeries {
  id: string;
  color: string;
  points: Array<{ x: number; y: number }>;
  fill?: boolean;
  /** Draw the line with dashes, for example a validation curve. */
  dash?: boolean;
}

export interface ChartMarker {
  x: number;
  /** Text shown on hover. */
  label: string;
}

interface LiveChartProps {
  series: ChartSeries[];
  xMin: number;
  xMax: number;
  yMin: number;
  yMax: number;
  yLabels: [string, string, string];
  xTicks: Array<{ value: number; label: string }>;
  /** Optional non-linear mapping from a game number to a 0–100 position. */
  xMap?: (value: number) => number;
  /** Optional horizontal reference line, for example 0.5 for an even match. */
  baseline?: number;
  /** Optional vertical lines, for example a change of arena reference. */
  markers?: ChartMarker[];
  emptyText: string;
  ariaLabel: string;
  className?: string;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

export default function LiveChart({
  series,
  xMin,
  xMax,
  yMin,
  yMax,
  yLabels,
  xTicks,
  xMap,
  baseline,
  markers = [],
  emptyText,
  ariaLabel,
  className = '',
}: LiveChartProps) {
  const spanX = Math.max(1, xMax - xMin);
  const spanY = Math.max(1e-9, yMax - yMin);
  const px = (x: number) => {
    if (xMap) return clamp(xMap(x), 0, 100);
    return ((clamp(x, xMin, xMax) - xMin) / spanX) * 100;
  };
  const py = (y: number) => 100 - ((clamp(y, yMin, yMax) - yMin) / spanY) * 100;

  const hasData = series.some((item) => item.points.length > 0);
  const verticalLines = xTicks.map((tick) => px(tick.value));

  return (
    <div className={`live-chart ${className}`}>
      <div className="live-chart-y" aria-hidden="true">
        <span>{yLabels[0]}</span>
        <span>{yLabels[1]}</span>
        <span>{yLabels[2]}</span>
      </div>

      <div className="live-chart-plot">
        <svg
          viewBox="0 0 100 100"
          preserveAspectRatio="none"
          role="img"
          aria-label={ariaLabel}
        >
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
            {baseline !== undefined && (
              <line
                className="is-baseline"
                x1="0"
                y1={py(baseline)}
                x2="100"
                y2={py(baseline)}
                vectorEffect="non-scaling-stroke"
              />
            )}
          </g>

          {series.map((item) => {
            if (item.points.length === 0) return null;
            const first = item.points[0];
            const last = item.points[item.points.length - 1];

            if (item.points.length === 1) {
              return (
                <line
                  key={item.id}
                  x1={px(first.x) - 0.5}
                  y1={py(first.y)}
                  x2={px(first.x) + 0.5}
                  y2={py(first.y)}
                  stroke={item.color}
                  strokeWidth={2.4}
                  strokeLinecap="round"
                  vectorEffect="non-scaling-stroke"
                />
              );
            }

            const line = item.points
              .map(
                (point, index) =>
                  `${index === 0 ? 'M' : 'L'}${px(point.x).toFixed(2)},${py(point.y).toFixed(2)}`,
              )
              .join(' ');

            return (
              <g key={item.id}>
                {item.fill && (
                  <path
                    d={`M${px(first.x).toFixed(2)},100 ${line.replace(/^M/, 'L')} L${px(last.x).toFixed(2)},100 Z`}
                    fill={item.color}
                    opacity={0.1}
                  />
                )}
                <path
                  d={line}
                  fill="none"
                  stroke={item.color}
                  strokeDasharray={item.dash ? '4 3' : undefined}
                  strokeWidth={2}
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  vectorEffect="non-scaling-stroke"
                />
              </g>
            );
          })}
        </svg>

        {markers.map((marker, index) => (
          <span
            key={`marker-${marker.x}-${index}`}
            className="live-chart-marker"
            style={{ left: `${px(marker.x)}%` }}
            title={marker.label}
            aria-hidden="true"
          />
        ))}

        {!hasData && <p className="live-chart-empty">{emptyText}</p>}

        {series.map((item) => {
          const last = item.points[item.points.length - 1];
          if (!last) return null;
          return (
            <span
              key={`${item.id}-dot`}
              className="live-chart-dot"
              style={{
                left: `${px(last.x)}%`,
                top: `${py(last.y)}%`,
                background: item.color,
              }}
              aria-hidden="true"
            />
          );
        })}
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
