import { useId } from 'react';
import { CELLS, RADIUS } from '../game/yavalath';

interface MiniBoardProps {
  board: ArrayLike<number>;
  lastMove: number | null;
  label: string;
}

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

export default function MiniBoard({ board, lastMove, label }: MiniBoardProps) {
  const uid = useId().replace(/:/g, '');
  const blackId = `mini-black-${uid}`;
  const blueId = `mini-blue-${uid}`;

  return (
    <svg className="mini-board" viewBox={VIEW_BOX} role="img" aria-label={label}>
      <defs>
        <radialGradient id={blackId} cx="34%" cy="26%" r="82%">
          <stop offset="0%" stopColor="#77777f" />
          <stop offset="46%" stopColor="#2b2b31" />
          <stop offset="100%" stopColor="#08080a" />
        </radialGradient>
        <radialGradient id={blueId} cx="34%" cy="26%" r="82%">
          <stop offset="0%" stopColor="#9ad3ff" />
          <stop offset="52%" stopColor="#0a84ff" />
          <stop offset="100%" stopColor="#0053c4" />
        </radialGradient>
      </defs>

      {CELLS.map((cell) => {
        const value = board[cell.index] ?? 0;
        return (
          <g key={cell.index}>
            <polygon className="mini-cell" points={HEX_POINTS.get(cell.index)} />
            {value !== 0 && (
              <circle
                className="mini-stone"
                cx={cell.x}
                cy={cell.y}
                r={0.71}
                fill={value === 1 ? `url(#${blackId})` : `url(#${blueId})`}
              />
            )}
            {lastMove === cell.index && (
              <circle className="mini-last" cx={cell.x} cy={cell.y} r={0.12} />
            )}
          </g>
        );
      })}
    </svg>
  );
}
