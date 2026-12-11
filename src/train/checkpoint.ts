import type { NetSample, OptimizerState } from '../game/nn';
import type { CalibrationBin } from './calibration';
import type { TrainingExample } from '../game/selfplay';
import type { CheckpointCopyInfo, RecentResult, TrainingPoint } from './types';

export interface CheckpointSnapshot {
  /** Added by loadCheckpoint when the stored snapshot has a version. */
  version?: number;
  savedAt: number;
  games: number;
  steps: number;
  blackWins: number;
  blueWins: number;
  draws: number;
  firstPlayerGames?: number;
  firstPlayerWins?: number;
  // Optional: checkpoints saved before the line3 counter start at zero.
  line3Losses?: number;
  line3VoluntaryLosses?: number;
  line3VoluntaryGames?: number;
  line3Games?: number;
  line3Recent?: number[];
  line3VoluntaryRecent?: number[];
  // Optional: per-cell counters added with the heatmap.
  cellMoves?: number[];
  cellLosses?: number[];
  valueBins?: CalibrationBin[];
  lengths: number[];
  evalWinRate: number | null;
  // Optional: checkpoints written before the arena feature do not have these.
  arenaScore?: number | null;
  arenaGamesPlayed?: number;
  arenaScoreReferenceGame?: number | null;
  referenceGame?: number | null;
  arenaPromotions?: number[];
  arenaElo?: number | null;
  referenceElo?: number;
  arenaFormat?: 'match200';
  policyLoss: number | null;
  valueLoss: number | null;
  lastResult: string | null;
  lastResultWinner: 1 | 2 | null;
  points: TrainingPoint[];
  recent: RecentResult[];
  weights: Float32Array[];
  referenceWeights?: Float32Array[] | null;
  // Added with the fixed validation set and the heuristic evaluation bot.
  validation?: NetSample[];
  validationPolicyLoss?: number | null;
  validationValueLoss?: number | null;
  validationGame?: number | null;
  evalOpponent?: 'random' | 'bot';
  // Version 2: replay buffer, Adam state and the 7-plane input.
  // Version 3: line3 voluntary/forced split with the forced-block rule.
  // Version 4: per-cell move and line3 loss counters for the heatmap.
  // Version 5: value calibration buckets.
  inputSize?: number;
  buffer?: TrainingExample[];
  optimizer?: OptimizerState | null;
}

const VERSION = 5;
const DB_NAME = 'yavalath-training';

type StoredCheckpoint = CheckpointSnapshot & { version: number };
const STORE_NAME = 'model';
const KEY = 'checkpoint';
const PLAY_KEY = 'play-model';
const PLAY_VERSION = 1;

export interface PlayModelSnapshot {
  savedAt: number;
  games: number;
  inputSize: number;
  weights: Float32Array[];
}

type StoredPlayModel = PlayModelSnapshot & { version: number };

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, 1);
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) db.createObjectStore(STORE_NAME);
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

function requestToPromise<T>(
  mode: IDBTransactionMode,
  run: (store: IDBObjectStore) => IDBRequest<T>,
): Promise<T> {
  return openDb().then(
    (db) =>
      new Promise<T>((resolve, reject) => {
        const tx = db.transaction(STORE_NAME, mode);
        const request = run(tx.objectStore(STORE_NAME));
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
        tx.oncomplete = () => db.close();
        tx.onerror = () => {
          db.close();
          reject(tx.error);
        };
        tx.onabort = () => {
          db.close();
          reject(tx.error);
        };
      }),
  );
}

export async function loadCheckpoint(): Promise<CheckpointSnapshot | null> {
  if (typeof indexedDB === 'undefined') return null;

  try {
    const value = await requestToPromise<StoredCheckpoint | undefined>('readonly', (store) =>
      store.get(KEY),
    );
    // Version 1 holds the 3-plane network and no replay buffer. It is accepted
    // so the worker can migrate it instead of silently discarding it.
    if (!value || value.version < 1 || value.version > VERSION) return null;
    if (!Array.isArray(value.weights) || value.weights.length === 0) return null;
    if (!Number.isFinite(value.games) || value.games < 0) return null;
    if (!Array.isArray(value.points) || !Array.isArray(value.recent)) return null;
    return value;
  } catch {
    return null;
  }
}

export async function saveCheckpoint(snapshot: CheckpointSnapshot): Promise<void> {
  if (typeof indexedDB === 'undefined') return;
  await requestToPromise<IDBValidKey>('readwrite', (store) =>
    store.put({ ...snapshot, version: VERSION }, KEY),
  );
}

export async function clearCheckpoint(): Promise<void> {
  if (typeof indexedDB === 'undefined') return;
  await requestToPromise<undefined>('readwrite', (store) => store.delete(KEY));
}

/**
 * Named copies live beside the running checkpoint and are never overwritten by
 * a save. The index keeps the list light: only metadata is read to display it.
 */
const COPY_PREFIX = 'copy:';
const COPY_INDEX_KEY = 'copy-index';
const MAX_COPIES = 20;

interface CopyIndex {
  items: CheckpointCopyInfo[];
}

function isCopyInfo(value: unknown): value is CheckpointCopyInfo {
  if (!value || typeof value !== 'object') return false;
  const info = value as Partial<CheckpointCopyInfo>;
  return (
    typeof info.key === 'string' &&
    info.key.startsWith(COPY_PREFIX) &&
    typeof info.name === 'string' &&
    Number.isFinite(info.savedAt) &&
    Number.isFinite(info.games) &&
    (info.elo === null || Number.isFinite(info.elo))
  );
}

export async function listCheckpointCopies(): Promise<CheckpointCopyInfo[]> {
  if (typeof indexedDB === 'undefined') return [];

  try {
    const stored = await requestToPromise<CopyIndex | undefined>('readonly', (store) =>
      store.get(COPY_INDEX_KEY),
    );
    if (!stored || !Array.isArray(stored.items)) return [];
    return stored.items.filter(isCopyInfo).slice(0, MAX_COPIES);
  } catch {
    return [];
  }
}

export async function saveCheckpointCopy(
  name: string,
  snapshot: CheckpointSnapshot,
): Promise<CheckpointCopyInfo[]> {
  if (typeof indexedDB === 'undefined') return [];

  const clean = name.trim().replace(/\s+/g, ' ').slice(0, 40) || 'Copie';
  const key = `${COPY_PREFIX}${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
  const info: CheckpointCopyInfo = {
    key,
    name: clean,
    savedAt: snapshot.savedAt,
    games: snapshot.games,
    elo: typeof snapshot.arenaElo === 'number' ? snapshot.arenaElo : null,
  };

  await requestToPromise<IDBValidKey>('readwrite', (store) =>
    store.put({ ...snapshot, version: VERSION, copyName: clean, copyKey: key }, key),
  );

  const items = await listCheckpointCopies();
  const next = [info, ...items.filter((item) => item.key !== key)].slice(0, MAX_COPIES);
  await requestToPromise<IDBValidKey>('readwrite', (store) =>
    store.put({ items: next }, COPY_INDEX_KEY),
  );
  return next;
}

export async function loadCheckpointCopy(key: string): Promise<CheckpointSnapshot | null> {
  if (typeof indexedDB === 'undefined' || !key.startsWith(COPY_PREFIX)) return null;

  try {
    const value = await requestToPromise<StoredCheckpoint | undefined>('readonly', (store) =>
      store.get(key),
    );
    if (!value || value.version < 1 || value.version > VERSION) return null;
    if (!Array.isArray(value.weights) || value.weights.length === 0) return null;
    if (!Number.isFinite(value.games) || value.games <= 0) return null;
    return value;
  } catch {
    return null;
  }
}

/**
 * Small copy of the current weights for the game worker. The full checkpoint
 * also holds the replay buffer, so the game must not read it on every move.
 */
export async function savePlayModel(snapshot: PlayModelSnapshot): Promise<void> {
  if (typeof indexedDB === 'undefined') return;
  await requestToPromise<IDBValidKey>('readwrite', (store) =>
    store.put({ ...snapshot, version: PLAY_VERSION }, PLAY_KEY),
  );
}

export async function loadPlayModel(): Promise<PlayModelSnapshot | null> {
  if (typeof indexedDB === 'undefined') return null;

  try {
    const value = await requestToPromise<StoredPlayModel | undefined>('readonly', (store) =>
      store.get(PLAY_KEY),
    );
    if (!value || value.version !== PLAY_VERSION) return null;
    if (!Number.isFinite(value.games) || value.games < 0) return null;
    if (!Number.isFinite(value.inputSize) || value.inputSize <= 0) return null;
    if (!Array.isArray(value.weights) || value.weights.length === 0) return null;
    return value;
  } catch {
    return null;
  }
}

export async function clearPlayModel(): Promise<void> {
  if (typeof indexedDB === 'undefined') return;
  await requestToPromise<undefined>('readwrite', (store) => store.delete(PLAY_KEY));
}
