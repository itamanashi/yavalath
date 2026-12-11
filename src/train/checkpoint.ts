import type { NetSample } from '../game/nn';
import type { RecentResult, TrainingPoint } from './types';

/** One arena match result, kept for the reference promotion window. */
export interface ArenaSample {
  points: number;
  games: number;
}

export interface CheckpointSnapshot {
  savedAt: number;
  games: number;
  steps: number;
  blackWins: number;
  blueWins: number;
  draws: number;
  // Optional: checkpoints saved before the line3 counter start at zero.
  line3Losses?: number;
  line3Games?: number;
  line3Recent?: number[];
  lengths: number[];
  evalWinRate: number | null;
  // Optional: checkpoints written before the arena feature do not have these.
  arenaScore?: number | null;
  arenaGamesPlayed?: number;
  referenceGame?: number | null;
  arenaRecent?: ArenaSample[];
  arenaPromotions?: number[];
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
  evalOpponent?: 'random' | 'bot';
}

const VERSION = 1;
const DB_NAME = 'yavalath-training';

type StoredCheckpoint = CheckpointSnapshot & { version: number };
const STORE_NAME = 'model';
const KEY = 'checkpoint';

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
    if (!value || value.version !== VERSION) return null;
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
