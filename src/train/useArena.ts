import { useCallback, useEffect, useRef, useState } from 'react';
import type { ArenaEvent, ArenaProgress } from './types';

export type ArenaStatus = 'idle' | 'running';

export interface ArenaController {
  status: ArenaStatus;
  result: ArenaProgress | null;
  error: string | null;
  start: (keyA: string, keyB: string, games: number) => void;
  stop: () => void;
}

export function useArena(): ArenaController {
  const [status, setStatus] = useState<ArenaStatus>('idle');
  const [result, setResult] = useState<ArenaProgress | null>(null);
  const [error, setError] = useState<string | null>(null);
  const workerRef = useRef<Worker | null>(null);

  useEffect(() => {
    let worker: Worker;

    try {
      worker = new Worker(new URL('./arena.worker.ts', import.meta.url), {
        type: 'module',
      });
    } catch {
      setError('L’arène n’a pas pu démarrer dans ce navigateur.');
      return;
    }

    worker.onmessage = (event: MessageEvent<ArenaEvent>) => {
      const message = event.data;
      if (message.type === 'progress' || message.type === 'done') {
        setResult({
          played: message.played,
          total: message.total,
          winsA: message.winsA,
          draws: message.draws,
          winsB: message.winsB,
        });
        if (message.type === 'done') setStatus('idle');
        return;
      }
      if (message.type === 'error') {
        setError(message.message);
        setStatus('idle');
      }
    };

    worker.onerror = () => {
      setError('L’arène s’est arrêtée. Rechargez la page pour la relancer.');
      setStatus('idle');
    };

    workerRef.current = worker;

    return () => {
      worker.terminate();
      workerRef.current = null;
    };
  }, []);

  const start = useCallback((keyA: string, keyB: string, games: number) => {
    const worker = workerRef.current;
    if (!worker) return;
    setError(null);
    setResult(null);
    setStatus('running');
    worker.postMessage({ type: 'start', keyA, keyB, games });
  }, []);

  const stop = useCallback(() => {
    workerRef.current?.postMessage({ type: 'stop' });
    setStatus('idle');
  }, []);

  return { status, result, error, start, stop };
}
