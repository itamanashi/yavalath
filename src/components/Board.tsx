import { useEffect, useRef, useState, type KeyboardEvent } from 'react';
import {
  CELLS,
  CENTER_INDEX,
  RADIUS,
  RAY,
  type Board as BoardState,
  type GameResult,
  type Player,
} from '../game/yavalath';

interface BoardProps {
  board: BoardState;
  turn: Player;
  lastMove: number | null;
  result: GameResult | null;
  interactive: boolean;
  onPlay: (index: number) => void;
}

const SHRINK = 0.955;
const PAD = 0.62;
const VIEW_WIDTH = 2 * (Math.sqrt(3) * RADIUS + Math.sqrt(3) / 2) + PAD * 2;
const VIEW_HEIGHT = 2 * (1.5 * RADIUS + 1) + PAD * 2;
const VIEW_BOX = `${-VIEW_WIDTH / 2} ${-VIEW_HEIGHT / 2} ${VIEW_WIDTH} ${VIEW_HEIGHT}`;

const ARROW_DIRECTIONS: Record<string, number> = {
  ArrowRight: 0,
  ArrowUp: 1,
  ArrowLeft: 3,
  ArrowDown: 4,
};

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

function nextEmptyNeighbor(board: BoardState, index: number): number {
  for (let direction = 0; direction < 6; direction += 1) {
    const neighbor = RAY[index * 6 + direction];
    if (neighbor !== -1 && board[neighbor] === 0) return neighbor;
  }
  return -1;
}

export default function Board({ board, turn, lastMove, result, interactive, onPlay }: BoardProps) {
  const [hovered, setHovered] = useState<number | null>(null);
  const [focusIndex, setFocusIndex] = useState(CENTER_INDEX);
  const cellRefs = useRef(new Map<number, SVGGElement>());

  const lineSet = new Set(result?.line ?? []);
  const lineTone = result?.reason === 'line3' ? 'loss' : result?.reason === 'line4' ? 'win' : null;

  useEffect(() => {
    if (board[focusIndex] !== 0) {
      const available = CELLS.find((cell) => board[cell.index] === 0);
      if (available) setFocusIndex(available.index);
    }
  }, [board, focusIndex]);

  useEffect(() => {
    if (board.every((value) => value === 0)) setFocusIndex(CENTER_INDEX);
  }, [board]);

  const playAt = (index: number) => {
    if (!interactive || board[index] !== 0) return;
    const nextCell = nextEmptyNeighbor(board, index);
    onPlay(index);
    if (nextCell !== -1) {
      setFocusIndex(nextCell);
      cellRefs.current.get(nextCell)?.focus();
    }
  };

  const moveFocus = (index: number) => {
    if (interactive && board[index] === 0) setFocusIndex(index);
    cellRefs.current.get(index)?.focus();
  };

  return (
    <svg
      className="board"
      viewBox={VIEW_BOX}
      role="group"
      aria-label="Plateau hexagonal de Yavalath, 61 cases. Flèches pour naviguer, Entrée pour poser une pierre."
    >
      <defs>
        <linearGradient id="cell-surface" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#ffffff" />
          <stop offset="100%" stopColor="#f3f4f8" />
        </linearGradient>
        <radialGradient id="stone-black" cx="34%" cy="26%" r="82%">
          <stop offset="0%" stopColor="#77777f" />
          <stop offset="46%" stopColor="#2b2b31" />
          <stop offset="100%" stopColor="#08080a" />
        </radialGradient>
        <radialGradient id="stone-blue" cx="34%" cy="26%" r="82%">
          <stop offset="0%" stopColor="#9ad3ff" />
          <stop offset="52%" stopColor="#0a84ff" />
          <stop offset="100%" stopColor="#0053c4" />
        </radialGradient>
        <filter id="stone-shadow" x="-50%" y="-50%" width="200%" height="200%">
          <feDropShadow
            dx="0"
            dy="0.055"
            stdDeviation="0.065"
            floodColor="#141a2b"
            floodOpacity="0.34"
          />
        </filter>
      </defs>

      {CELLS.map((cell) => {
        const value = board[cell.index];
        const isLast = lastMove === cell.index;
        const isLine = lineSet.has(cell.index);
        const playable = interactive && value === 0;
        const points = HEX_POINTS.get(cell.index) ?? '';
        const label =
          value === 0
            ? `Case ${cell.index + 1}, libre`
            : `Case ${cell.index + 1}, pierre ${value === 1 ? 'noire' : 'bleue'}`;

        return (
          <g
            key={cell.index}
            ref={(node) => {
              if (node) cellRefs.current.set(cell.index, node);
              else cellRefs.current.delete(cell.index);
            }}
            className={`cell${playable ? ' is-playable' : ''}${isLine && lineTone ? ` is-${lineTone}` : ''}`}
            role={playable ? 'button' : undefined}
            tabIndex={playable && focusIndex === cell.index ? 0 : -1}
            aria-label={label}
            onClick={playable ? () => playAt(cell.index) : undefined}
            onPointerEnter={() => setHovered(cell.index)}
            onPointerLeave={() =>
              setHovered((current) => (current === cell.index ? null : current))
            }
            onFocus={() => {
              setHovered(cell.index);
              if (playable) setFocusIndex(cell.index);
            }}
            onBlur={() => setHovered((current) => (current === cell.index ? null : current))}
            onKeyDown={(event: KeyboardEvent<SVGGElement>) => {
              const direction = ARROW_DIRECTIONS[event.key];
              if (direction !== undefined) {
                event.preventDefault();
                const target = RAY[cell.index * 6 + direction];
                if (target !== -1) moveFocus(target);
                return;
              }
              if (playable && (event.key === 'Enter' || event.key === ' ')) {
                event.preventDefault();
                playAt(cell.index);
              }
            }}
          >
            <polygon points={points} />

            {value !== 0 && (
              <g className="stone" filter="url(#stone-shadow)">
                <circle
                  cx={cell.x}
                  cy={cell.y}
                  r={0.705}
                  fill={value === 1 ? 'url(#stone-black)' : 'url(#stone-blue)'}
                />
                <ellipse
                  cx={cell.x - 0.2}
                  cy={cell.y - 0.27}
                  rx={0.24}
                  ry={0.13}
                  transform={`rotate(-32 ${cell.x - 0.2} ${cell.y - 0.27})`}
                  fill="rgba(255,255,255,0.5)"
                />
                {isLast && <circle className="last-dot" cx={cell.x} cy={cell.y} r={0.12} />}
              </g>
            )}

            {playable && hovered === cell.index && (
              <circle
                className="ghost"
                cx={cell.x}
                cy={cell.y}
                r={0.68}
                fill={turn === 1 ? '#16161a' : '#0a84ff'}
              />
            )}

            {isLine && lineTone && (
              <circle className={`line-ring is-${lineTone}`} cx={cell.x} cy={cell.y} r={0.84} />
            )}
          </g>
        );
      })}
    </svg>
  );
}
