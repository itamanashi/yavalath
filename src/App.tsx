import { useEffect, useRef, useState } from 'react';
import Board from './components/Board';
import TrainingDashboard from './components/TrainingDashboard';
import TrainingPanel from './components/TrainingPanel';
import ArenaDashboard from './components/ArenaDashboard';
import { useTrainer } from './train/useTrainer';
import {
  BOARD_SIZE,
  createBoard,
  evaluateMove,
  otherPlayer,
  type Board as BoardGrid,
  type GameResult,
  type Player,
} from './game/yavalath';

const AI_TIME_MS = 1300;
const AI_WATCHDOG_MS = AI_TIME_MS + 1800;
/** Minimum time between two stones in the AI vs AI mode, so the game stays readable. */
const AUTO_MIN_GAP_MS = 480;

type Mode = 'duo' | 'solo' | 'auto';
type View = 'play' | 'train' | 'arena';

interface ResultCopy {
  title: string;
  detail: string;
  tone: 'win' | 'loss' | 'draw';
  stone: 'black' | 'blue' | 'none';
}

function resultCopy(result: GameResult, mode: Mode): ResultCopy {
  if (result.reason === 'draw') {
    return {
      title: 'Match nul',
      detail: 'Le plateau est plein. Personne n’a aligné quatre pierres.',
      tone: 'draw',
      stone: 'none',
    };
  }

  const winnerBlack = result.winner === 1;

  if (mode === 'solo') {
    const won = winnerBlack;
    const detail =
      result.reason === 'line4'
        ? won
          ? 'Vous alignez quatre pierres.'
          : 'L’ordinateur aligne quatre pierres.'
        : won
          ? 'L’ordinateur a formé une ligne de trois.'
          : 'Vous avez formé une ligne de trois.';

    return {
      title: won ? 'Victoire' : 'Défaite',
      detail,
      tone: won ? 'win' : 'loss',
      stone: winnerBlack ? 'black' : 'blue',
    };
  }

  return {
    title: winnerBlack ? 'Les Noirs gagnent' : 'Les Bleus gagnent',
    detail:
      result.reason === 'line4'
        ? 'Ligne de quatre pierres.'
        : winnerBlack
          ? 'Les Bleus ont formé une ligne de trois.'
          : 'Les Noirs ont formé une ligne de trois.',
    tone: 'win',
    stone: winnerBlack ? 'black' : 'blue',
  };
}

/** Tiny last-resort opponent used only if the worker cannot answer. */
function fallbackMove(board: BoardGrid): number {
  const free: number[] = [];
  for (let index = 0; index < BOARD_SIZE; index += 1) {
    if (board[index] === 0) free.push(index);
  }
  if (free.length === 0) return -1;
  return free[Math.floor(Math.random() * free.length)];
}

interface PlayerRowProps {
  name: string;
  meta: string;
  black: boolean;
  active: boolean;
  thinking: boolean;
}

function PlayerRow({ name, meta, black, active, thinking }: PlayerRowProps) {
  return (
    <div className={`player${active ? ' is-active' : ''}${thinking ? ' is-thinking' : ''}`} role="listitem">
      <span className={`player-stone ${black ? 'is-black' : 'is-blue'}`} aria-hidden="true" />
      <span className="player-meta">
        <span className="player-name">{name}</span>
        <span className="player-sub">{meta}</span>
      </span>
      {active && <span className="player-turn">{thinking ? 'réflexion' : 'à jouer'}</span>}
    </div>
  );
}

export default function App() {
  const [view, setView] = useState<View>('play');
  const [mode, setMode] = useState<Mode>('solo');
  const trainer = useTrainer();
  const [board, setBoard] = useState<BoardGrid>(createBoard);
  const [turn, setTurn] = useState<Player>(1);
  const [history, setHistory] = useState<number[]>([]);
  const [result, setResult] = useState<GameResult | null>(null);
  const [thinking, setThinking] = useState(false);
  const [aiEngine, setAiEngine] = useState<'net' | 'mcts' | null>(null);

  const workerRef = useRef<Worker | null>(null);
  const requestRef = useRef(0);
  const watchdogRef = useRef(0);
  const paceRef = useRef(0);
  const lastMoveAtRef = useRef(0);
  const commitAiRef = useRef<(move: number, player: Player) => void>(() => {});
  // The AI chain reads these refs, never the rendered state: two moves can be
  // committed before React renders, and a stale closure would drop one.
  const boardRef = useRef<BoardGrid>(board);
  const turnRef = useRef<Player>(turn);
  const resultRef = useRef<GameResult | null>(result);
  const historyRef = useRef<number[]>(history);
  const modeRef = useRef<Mode>(mode);

  function applyMove(index: number, player: Player) {
    if (
      resultRef.current ||
      turnRef.current !== player ||
      index < 0 ||
      index >= BOARD_SIZE ||
      boardRef.current[index] !== 0
    ) {
      return;
    }

    const nextBoard = boardRef.current.slice();
    nextBoard[index] = player;
    const outcome = evaluateMove(nextBoard, index, player);

    boardRef.current = nextBoard;
    historyRef.current = [...historyRef.current, index];
    lastMoveAtRef.current = performance.now();
    setBoard(nextBoard);
    setHistory(historyRef.current);

    if (outcome) {
      resultRef.current = outcome;
      setResult(outcome);
      setThinking(false);
      requestRef.current += 1;
      window.clearTimeout(watchdogRef.current);
      return;
    }

    const nextTurn = otherPlayer(player);
    turnRef.current = nextTurn;
    setTurn(nextTurn);

    if (modeRef.current === 'auto' || (modeRef.current === 'solo' && nextTurn === 2)) {
      startAi(nextBoard, nextTurn);
    }
  }

  function startAi(nextBoard: BoardGrid, player: Player) {
    setThinking(true);
    const id = requestRef.current + 1;
    requestRef.current = id;
    window.clearTimeout(watchdogRef.current);

    watchdogRef.current = window.setTimeout(() => {
      if (requestRef.current !== id) return;
      commitAiRef.current(fallbackMove(nextBoard), player);
    }, AI_WATCHDOG_MS);

    const worker = workerRef.current;
    if (worker) {
      worker.postMessage({
        id,
        board: nextBoard,
        player,
        timeMs: AI_TIME_MS,
        lastMove: historyRef.current[historyRef.current.length - 1] ?? null,
      });
    } else {
      window.setTimeout(() => {
        if (requestRef.current !== id) return;
        commitAiRef.current(fallbackMove(nextBoard), player);
      }, 60);
    }
  }

  function resetGame(autoStart = modeRef.current === 'auto') {
    requestRef.current += 1;
    window.clearTimeout(watchdogRef.current);
    window.clearTimeout(paceRef.current);
    lastMoveAtRef.current = 0;
    const fresh = createBoard();
    boardRef.current = fresh;
    turnRef.current = 1;
    historyRef.current = [];
    resultRef.current = null;
    setBoard(fresh);
    setTurn(1);
    setHistory([]);
    setResult(null);
    setThinking(false);
    setAiEngine(null);
    if (autoStart) startAi(fresh, 1);
  }

  function changeMode(nextMode: Mode) {
    if (nextMode === modeRef.current) return;
    modeRef.current = nextMode;
    setMode(nextMode);
    resetGame(nextMode === 'auto');
  }

  function undo() {
    if (historyRef.current.length === 0 || modeRef.current === 'auto') return;

    requestRef.current += 1;
    window.clearTimeout(watchdogRef.current);
    window.clearTimeout(paceRef.current);
    setThinking(false);

    const current = historyRef.current;
    const plies = modeRef.current === 'solo' && current.length % 2 === 0 ? 2 : 1;
    const kept = current.slice(0, Math.max(0, current.length - plies));
    const nextBoard = createBoard();
    kept.forEach((cell, index) => {
      nextBoard[cell] = index % 2 === 0 ? 1 : 2;
    });

    const nextTurn: Player = kept.length % 2 === 0 ? 1 : 2;
    boardRef.current = nextBoard;
    historyRef.current = kept;
    turnRef.current = nextTurn;
    resultRef.current = null;
    setBoard(nextBoard);
    setTurn(nextTurn);
    setHistory(kept);
    setResult(null);
  }

  useEffect(() => {
    commitAiRef.current = (move: number, player: Player) => {
      window.clearTimeout(watchdogRef.current);

      if (resultRef.current || turnRef.current !== player) {
        setThinking(false);
        return;
      }

      requestRef.current += 1;
      setThinking(false);

      const current = boardRef.current;
      if (Number.isInteger(move) && move >= 0 && move < BOARD_SIZE && current[move] === 0) {
        applyMove(move, player);
        return;
      }

      const fallback = current.findIndex((value) => value === 0);
      if (fallback !== -1) applyMove(fallback, player);
    };
  });

  // Safety net: if an auto game ever sits idle with no result, restart the AI.
  useEffect(() => {
    if (mode !== 'auto' || result || thinking) return;
    const timer = window.setTimeout(() => {
      if (modeRef.current !== 'auto' || resultRef.current) return;
      startAi(boardRef.current, turnRef.current);
    }, 900);
    return () => window.clearTimeout(timer);
  }, [mode, result, thinking, board, turn]);

  useEffect(() => {
    let worker: Worker | null = null;

    try {
      worker = new Worker(new URL('./game/ai.worker.ts', import.meta.url), { type: 'module' });
      worker.onmessage = (
        event: MessageEvent<{
          id: number;
          move: number;
          player: Player;
          engine: 'net' | 'mcts';
        }>,
      ) => {
        if (event.data.id !== requestRef.current) return;
        window.clearTimeout(watchdogRef.current);

        const { move, player, engine } = event.data;
        setAiEngine(engine);
        if (modeRef.current === 'auto') {
          const wait = Math.max(0, AUTO_MIN_GAP_MS - (performance.now() - lastMoveAtRef.current));
          if (wait > 0) {
            const id = requestRef.current;
            window.clearTimeout(paceRef.current);
            paceRef.current = window.setTimeout(() => {
              if (requestRef.current !== id) return;
              commitAiRef.current(move, player);
            }, wait);
            return;
          }
        }

        commitAiRef.current(move, player);
      };
      worker.onerror = () => {
        workerRef.current = null;
        setAiEngine(null);
      };
      workerRef.current = worker;
    } catch {
      workerRef.current = null;
    }

    return () => {
      worker?.terminate();
      workerRef.current = null;
    };
  }, []);

  useEffect(() => {
    workerRef.current?.postMessage({ type: 'refresh' });
  }, [trainer.checkpoint?.game, view]);

  const copy = result ? resultCopy(result, mode) : null;
  const interactive = !result && !thinking && (mode === 'duo' || (mode === 'solo' && turn === 1));
  const statusTitle = copy
    ? copy.title
    : mode === 'auto'
      ? thinking
        ? `L’IA ${turn === 1 ? 'noire' : 'bleue'} réfléchit`
        : 'Partie automatique'
      : thinking
        ? 'L’ordinateur réfléchit'
        : mode === 'solo'
          ? 'À vous de jouer'
          : `Au tour des ${turn === 1 ? 'Noirs' : 'Bleus'}`;
  const orbTone = copy
    ? copy.stone === 'black'
      ? 'is-black'
      : copy.stone === 'blue'
        ? 'is-blue'
        : 'is-idle'
    : turn === 1
      ? 'is-black'
      : 'is-blue';
  const statusSub = copy
    ? copy.detail
    : mode === 'auto'
      ? 'Les deux camps jouent seuls. Relancez quand vous voulez.'
      : thinking
        ? aiEngine === 'net'
          ? 'Le réseau entraîné évalue les coups.'
          : 'Recherche tactique en cours.'
        : 'Posez une pierre sur une case libre.';
  const lastMove = history.length > 0 ? history[history.length - 1] : null;

  return (
    <main className="page">
      <div className="app">
        <section
          className={`board-pane${view !== 'play' ? ' board-pane--train' : ''}`}
          aria-label={
            view === 'train'
              ? 'Entraînement de l’IA'
              : view === 'arena'
                ? 'Arène des modèles'
                : 'Plateau de jeu'
          }
        >
          <header className="stage-head">
            <div className="stage-brand">
            <div className="wordmark">
              <span className="mark" aria-hidden="true">
                <svg viewBox="0 0 24 24">
                  <defs>
                    <linearGradient id="mark-gradient" x1="0" y1="0" x2="1" y2="1">
                      <stop offset="0" stopColor="#6cb8ff" />
                      <stop offset="1" stopColor="#0063d8" />
                    </linearGradient>
                  </defs>
                  <polygon
                    points="12,2 20.66,7 20.66,17 12,22 3.34,17 3.34,7"
                    fill="url(#mark-gradient)"
                  />
                  <polygon
                    points="12,8 15.46,10 15.46,14 12,16 8.54,14 8.54,10"
                    fill="#ffffff"
                    opacity="0.95"
                  />
                </svg>
              </span>
              <h1>Yavalath</h1>
            </div>
            <p className="tagline">Alignez quatre pierres. Trois, et vous perdez.</p>
            </div>

            <nav className="mode-nav" aria-label="Section">
              <button
                type="button"
                className={view === 'play' ? 'is-active' : ''}
                aria-pressed={view === 'play'}
                onClick={() => setView('play')}
              >
                Jouer
              </button>
              <button
                type="button"
                className={view === 'train' ? 'is-active' : ''}
                aria-pressed={view === 'train'}
                onClick={() => setView('train')}
              >
                Entraîner
                {(trainer.status === 'running' || trainer.status === 'pausing') && (
                  <span className="mode-nav-dot" aria-hidden="true" />
                )}
              </button>
              <button
                type="button"
                className={view === 'arena' ? 'is-active' : ''}
                aria-pressed={view === 'arena'}
                onClick={() => setView('arena')}
              >
                Arène
              </button>
            </nav>
          </header>

          {view === 'play' ? (
            <>
          <div className="board-area">
            <div className="board-shell">
              <Board
                board={board}
                turn={turn}
                lastMove={lastMove}
                result={result}
                interactive={interactive}
                onPlay={(index) => applyMove(index, turn)}
              />
            </div>
          </div>

          <footer className="stage-foot">
            <span>
              {history.length === 0
                ? 'Plateau vide'
                : `${history.length} pierre${history.length > 1 ? 's' : ''} posée${history.length > 1 ? 's' : ''}`}
            </span>
            <span>{mode === 'auto' ? '61 cases · 2 IA' : '61 cases · 2 joueurs'}</span>
          </footer>
            </>
          ) : view === 'train' ? (
            <TrainingDashboard trainer={trainer} />
          ) : (
            <ArenaDashboard trainer={trainer} />
          )}
        </section>

        <aside className={`panel${view === 'play' ? '' : ' panel--train'}`}>
          {view === 'play' ? (
            <>
          <div className="segmented" role="group" aria-label="Mode de jeu">
            <button
              type="button"
              className={mode === 'duo' ? 'is-active' : ''}
              aria-pressed={mode === 'duo'}
              onClick={() => changeMode('duo')}
            >
              À deux
            </button>
            <button
              type="button"
              className={mode === 'solo' ? 'is-active' : ''}
              aria-pressed={mode === 'solo'}
              onClick={() => changeMode('solo')}
            >
              Ordinateur
            </button>
            <button
              type="button"
              className={mode === 'auto' ? 'is-active' : ''}
              aria-pressed={mode === 'auto'}
              onClick={() => changeMode('auto')}
            >
              IA vs IA
            </button>
          </div>

          <div
            className={`status${thinking ? ' is-thinking' : ''}${copy ? ` is-result is-${copy.tone}` : ''}`}
            role="status"
          >
            <span className={`orb ${orbTone}`} aria-hidden="true" />
            <div className="status-text">
              <p className="status-title">{statusTitle}</p>
              <p className="status-sub">{statusSub}</p>
            </div>
          </div>

          <div className="players" role="list">
            <PlayerRow
              name="Noir"
              meta={
                mode === 'solo'
                  ? 'Vous'
                  : mode === 'auto'
                    ? aiEngine === 'net'
                      ? 'Réseau entraîné'
                      : 'Intelligence artificielle'
                    : 'Joueur 1'
              }
              black
              active={!result && turn === 1}
              thinking={mode === 'auto' && thinking}
            />
            <PlayerRow
              name="Bleu"
              meta={
                mode === 'solo'
                  ? aiEngine === 'net'
                    ? 'Réseau entraîné'
                    : 'Ordinateur'
                  : mode === 'auto'
                    ? aiEngine === 'net'
                      ? 'Réseau entraîné'
                      : 'Intelligence artificielle'
                    : 'Joueur 2'
              }
              black={false}
              active={!result && turn === 2}
              thinking={thinking}
            />
          </div>

          <div className="actions">
            <button type="button" className="btn btn-primary" onClick={() => resetGame()}>
              {result ? 'Rejouer' : 'Nouvelle partie'}
            </button>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={undo}
              disabled={history.length === 0 || mode === 'auto'}
            >
              Annuler
            </button>
          </div>

          <section className="rules">
            <h3>Règles</h3>
            <ul>
              <li>
                <span className="rule-dot is-win" aria-hidden="true" />
                <span>
                  <strong>Quatre pierres</strong> ou plus alignées : victoire immédiate.
                </span>
              </li>
              <li>
                <span className="rule-dot is-loss" aria-hidden="true" />
                <span>
                  <strong>Trois pierres</strong> alignées : défaite immédiate.
                </span>
              </li>
              <li>
                <span className="rule-dot is-draw" aria-hidden="true" />
                <span>
                  <strong>Plateau plein</strong> : match nul.
                </span>
              </li>
            </ul>
            <p>
              Si un coup forme à la fois une ligne de trois et une ligne de quatre, la victoire
              l’emporte.
            </p>
            <p>Sans l’échange de couleurs au premier coup.</p>
          </section>

          <p className="credit">D’après le jeu de Cameron Browne, 2007.</p>
            </>
          ) : (
            <TrainingPanel trainer={trainer} />
          )}
        </aside>
      </div>
    </main>
  );
}
