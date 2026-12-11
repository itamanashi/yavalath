import { useCallback, useEffect, useRef, useState } from 'react';
import {
  EMPTY_METRICS,
  type CheckpointCopyInfo,
  type CheckpointInfo,
  type LiveGame,
  type TrainerEvent,
  type TrainerStatus,
  type RecentResult,
  type TrainMetrics,
  type TrainingPoint,
  type TrainSpeed,
} from './types';

export interface TrainerController {
  status: TrainerStatus;
  speed: TrainSpeed;
  metrics: TrainMetrics;
  points: TrainingPoint[];
  live: LiveGame | null;
  recent: RecentResult[];
  activity: string;
  error: string | null;
  checkpoint: CheckpointInfo | null;
  copies: CheckpointCopyInfo[];
  start: () => void;
  pause: () => void;
  reset: () => void;
  setSpeed: (speed: TrainSpeed) => void;
  saveCopy: (name: string) => void;
  restoreCopy: (key: string) => void;
}

export function useTrainer(): TrainerController {
  const [status, setStatus] = useState<TrainerStatus>('idle');
  const [speed, setSpeedState] = useState<TrainSpeed>('normal');
  const [metrics, setMetrics] = useState<TrainMetrics>({ ...EMPTY_METRICS });
  const [points, setPoints] = useState<TrainingPoint[]>([]);
  const [live, setLive] = useState<LiveGame | null>(null);
  const [recent, setRecent] = useState<RecentResult[]>([]);
  const [activity, setActivity] = useState('Prêt à apprendre.');
  const [error, setError] = useState<string | null>(null);
  const [checkpoint, setCheckpoint] = useState<CheckpointInfo | null>(null);
  const [copies, setCopies] = useState<CheckpointCopyInfo[]>([]);

  const workerRef = useRef<Worker | null>(null);
  const resettingRef = useRef(false);
  const resetTimerRef = useRef(0);

  useEffect(() => {
    let worker: Worker;

    if (navigator.storage?.persist) {
      void navigator.storage.persist().catch(() => {});
    }

    try {
      worker = new Worker(new URL('./trainer.worker.ts', import.meta.url), {
        type: 'module',
      });
    } catch {
      setError('Le moteur d’entraînement n’a pas pu démarrer dans ce navigateur.');
      return;
    }

    worker.onmessage = (event: MessageEvent<TrainerEvent>) => {
      const message = event.data;

      if (message.type === 'reset') {
        window.clearTimeout(resetTimerRef.current);
        resettingRef.current = false;
        setStatus('idle');
        setMetrics({ ...EMPTY_METRICS });
        setPoints([]);
        setLive(null);
        setRecent([]);
        setCheckpoint(null);
        setActivity('Prêt à apprendre.');
        setError(null);
        return;
      }

      if (resettingRef.current) return;

      switch (message.type) {
        case 'status':
          setStatus(message.status);
          break;
        case 'activity':
          setActivity(message.text);
          break;
        case 'live':
          setLive(message.live);
          break;
        case 'restored':
          setMetrics(message.metrics);
          setPoints(message.points);
          setRecent(message.recent);
          setCheckpoint({ game: message.metrics.games, savedAt: message.savedAt });
          worker.postMessage({ type: 'list-copies' });
          break;
        case 'checkpoint':
          setCheckpoint({ game: message.game, savedAt: message.savedAt });
          break;
        case 'copies':
          setCopies(message.copies);
          break;
        case 'copy-restored':
          window.location.reload();
          break;
        case 'metrics': {
          setMetrics(message.metrics);
          setPoints((current) => {
            if (message.point.game <= 0) return current;
            if (current.length > 0 && current[current.length - 1].game === message.point.game) {
              return current;
            }
            return [...current, message.point];
          });

          const resultText = message.metrics.lastResult;
          if (message.metrics.games > 0 && resultText) {
            const entry: RecentResult = {
              game: message.metrics.games,
              text: resultText,
              winner: message.metrics.lastResultWinner,
            };
            setRecent((current) => {
              if (current.length > 0 && current[0].game === entry.game) return current;
              return [entry, ...current].slice(0, 30);
            });
          }
          break;
        }
        case 'error':
          window.clearTimeout(resetTimerRef.current);
          resettingRef.current = false;
          setError(message.message);
          setStatus('idle');
          break;
      }
    };

    worker.onerror = () => {
      window.clearTimeout(resetTimerRef.current);
      resettingRef.current = false;
      setError('Le moteur d’entraînement s’est arrêté. Rechargez la page pour le relancer.');
      setStatus('idle');
    };

    workerRef.current = worker;

    return () => {
      window.clearTimeout(resetTimerRef.current);
      worker.terminate();
      workerRef.current = null;
    };
  }, []);

  useEffect(() => {
    const save = () => {
      if (workerRef.current) workerRef.current.postMessage({ type: 'save' });
    };
    const onVisibility = () => {
      if (document.visibilityState === 'hidden') save();
    };

    window.addEventListener('pagehide', save);
    document.addEventListener('visibilitychange', onVisibility);
    return () => {
      window.removeEventListener('pagehide', save);
      document.removeEventListener('visibilitychange', onVisibility);
    };
  }, []);

  const start = useCallback(() => {
    const worker = workerRef.current;
    if (!worker) return;
    setError(null);
    setStatus('running');
    worker.postMessage({ type: 'start' });
  }, []);

  const pause = useCallback(() => {
    const worker = workerRef.current;
    if (!worker) return;
    setStatus((current) => (current === 'running' ? 'pausing' : current));
    worker.postMessage({ type: 'pause' });
  }, []);

  const reset = useCallback(() => {
    const worker = workerRef.current;
    if (!worker) return;
    resettingRef.current = true;
    window.clearTimeout(resetTimerRef.current);
    resetTimerRef.current = window.setTimeout(() => {
      resettingRef.current = false;
      setActivity('Réinitialisation incomplète.');
      setError('La réinitialisation n’a pas répondu. Rechargez la page.');
    }, 5000);
    setStatus('idle');
    setMetrics({ ...EMPTY_METRICS });
    setPoints([]);
    setLive(null);
    setRecent([]);
    setCheckpoint(null);
    setActivity('Réinitialisation du réseau…');
    setError(null);
    worker.postMessage({ type: 'reset' });
  }, []);

  const setSpeed = useCallback((next: TrainSpeed) => {
    const worker = workerRef.current;
    setSpeedState(next);
    worker?.postMessage({ type: 'speed', speed: next });
  }, []);

  const saveCopy = useCallback((name: string) => {
    workerRef.current?.postMessage({ type: 'save-copy', name });
  }, []);

  const restoreCopy = useCallback((key: string) => {
    workerRef.current?.postMessage({ type: 'restore-copy', key });
  }, []);

  return {
    status,
    speed,
    metrics,
    points,
    live,
    recent,
    activity,
    error,
    checkpoint,
    copies,
    start,
    pause,
    reset,
    setSpeed,
    saveCopy,
    restoreCopy,
  };
}
