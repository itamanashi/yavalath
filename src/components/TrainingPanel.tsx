import { useEffect, useState } from 'react';
import type { TrainerController } from '../train/useTrainer';
import type { TrainerStatus, TrainSpeed } from '../train/types';
import MiniBoard from './MiniBoard';
import { NETWORK_INFO } from '../game/nn';
import { SPEED_LABEL } from '../train/config';

const EMPTY_BOARD = new Uint8Array(61);
const NUMBER = new Intl.NumberFormat('fr-FR');
const COPY_DATE = new Intl.DateTimeFormat('fr-FR', {
  day: '2-digit',
  month: '2-digit',
  hour: '2-digit',
  minute: '2-digit',
});

const STATUS_TITLE: Record<TrainerStatus, string> = {
  idle: 'Prêt à apprendre',
  running: 'Entraînement en cours',
  pausing: 'Mise en pause…',
  paused: 'Entraînement en pause',
};

const SPEEDS: Array<{ value: TrainSpeed; label: string }> = [
  { value: 'slow', label: 'Lent' },
  { value: 'normal', label: 'Normal' },
  { value: 'fast', label: 'Rapide' },
];

interface TrainingPanelProps {
  trainer: TrainerController;
}

export default function TrainingPanel({ trainer }: TrainingPanelProps) {
  const { status, speed, metrics, live, recent, activity, error, checkpoint, copies } = trainer;
  const [confirmReset, setConfirmReset] = useState(false);
  const [copyName, setCopyName] = useState(`${SPEED_LABEL[speed]} · max`);
  const [confirmRestore, setConfirmRestore] = useState<string | null>(null);

  useEffect(() => {
    if (!confirmReset) return;
    const timeout = window.setTimeout(() => setConfirmReset(false), 3500);
    return () => window.clearTimeout(timeout);
  }, [confirmReset]);

  useEffect(() => {
    setCopyName(`${SPEED_LABEL[speed]} · max`);
  }, [speed]);

  useEffect(() => {
    if (!confirmRestore) return;
    const timeout = window.setTimeout(() => setConfirmRestore(null), 3500);
    return () => window.clearTimeout(timeout);
  }, [confirmRestore]);

  const busy = status === 'running' || status === 'pausing';
  const primaryLabel =
    status === 'pausing'
      ? 'Pause…'
      : status === 'running'
        ? 'Mettre en pause'
        : status === 'paused'
          ? 'Reprendre'
          : 'Démarrer';

  const statusSub =
    status === 'running'
      ? live
        ? live.finished
          ? `Partie ${live.number} · terminée`
          : `Partie ${live.number} · coup ${live.moveNumber}`
        : `Partie ${metrics.games + 1}`
      : status === 'pausing'
        ? 'La partie en cours se termine.'
        : status === 'paused'
          ? `${metrics.games} parties · ${metrics.positions} positions`
          : metrics.games > 0
            ? 'Reprenez quand vous voulez.'
            : 'Le réseau part de zéro.';

  const liveLabel = live
    ? live.finished
      ? `Partie ${live.number} terminée, ${
          live.winner === null ? 'match nul' : live.winner === 1 ? 'Noir gagne' : 'Bleu gagne'
        }.`
      : `Partie ${live.number}, coup ${live.moveNumber}, ${live.turn === 1 ? 'Noir' : 'Bleu'} à jouer.`
    : 'Plateau vide, en attente de la première partie.';

  const liveTone = live
    ? live.finished
      ? live.winner === 1
        ? 'is-black'
        : live.winner === 2
          ? 'is-blue'
          : 'is-idle'
      : live.turn === 1
        ? 'is-black'
        : 'is-blue'
    : 'is-idle';

  const liveTurnLabel = live
    ? live.finished
      ? live.winner === null
        ? 'Match nul'
        : live.winner === 1
          ? 'Noir gagne'
          : 'Bleu gagne'
      : `${live.turn === 1 ? 'Noir' : 'Bleu'} à jouer`
    : 'Aucune partie';

  function handleReset() {
    if (!confirmReset) {
      setConfirmReset(true);
      return;
    }
    trainer.reset();
    setConfirmReset(false);
  }

  function handleSaveCopy() {
    const name = copyName.trim() || `${SPEED_LABEL[speed]} · max`;
    setCopyName(name);
    trainer.saveCopy(name);
  }

  function handleRestore(key: string) {
    if (confirmRestore !== key) {
      setConfirmRestore(key);
      return;
    }
    setConfirmRestore(null);
    trainer.restoreCopy(key);
  }

  return (
    <div className="train-panel">
      <div className={`train-state is-${status}`}>
        <span className="train-state-orb" aria-hidden="true" />
        <div className="train-state-text">
          <p className="train-state-title" role="status">
            {STATUS_TITLE[status]}
          </p>
          <p className="train-state-sub">{statusSub}</p>
        </div>
      </div>

      {error && <p className="train-error">{error}</p>}

      <div className="train-actions">
        <button
          type="button"
          className="btn btn-primary"
          onClick={busy ? trainer.pause : trainer.start}
          disabled={status === 'pausing'}
        >
          {primaryLabel}
        </button>
        <button
          type="button"
          className={`btn btn-secondary${confirmReset ? ' is-confirm' : ''}`}
          onClick={handleReset}
          disabled={status === 'idle' && metrics.games === 0}
        >
          {confirmReset ? 'Confirmer' : 'Réinitialiser'}
        </button>
      </div>

      {checkpoint && (
        <p className="train-save">
          <span className="train-save-dot" aria-hidden="true" />
          Modèle sauvegardé · partie {NUMBER.format(checkpoint.game)}
        </p>
      )}

      <div className="train-speed">
        <span className="control-label">Vitesse</span>
        <div
          className="segmented segmented--sm"
          role="group"
          aria-label="Vitesse d’entraînement"
        >
          {SPEEDS.map((option) => (
            <button
              key={option.value}
              type="button"
              className={speed === option.value ? 'is-active' : ''}
              aria-pressed={speed === option.value}
              onClick={() => trainer.setSpeed(option.value)}
            >
              {option.label}
            </button>
          ))}
        </div>
      </div>

      <section className="model-copies" aria-label="Copies du modèle">
        <div className="model-copies-head">
          <span className="control-label">Copies du modèle</span>
          <span className="model-copies-count">
            {copies.length === 0
              ? 'Aucune'
              : `${copies.length} gardée${copies.length > 1 ? 's' : ''}`}
          </span>
        </div>
        <p className="model-copies-note">
          Une copie garde les poids et la progression. Restaurer remplace le modèle actuel
          et recharge la page.
        </p>
        <div className="copy-form">
          <input
            type="text"
            value={copyName}
            maxLength={40}
            aria-label="Nom de la copie"
            onChange={(event) => setCopyName(event.target.value)}
          />
          <button
            type="button"
            className="btn btn-secondary"
            onClick={handleSaveCopy}
            disabled={metrics.games === 0}
          >
            Sauvegarder
          </button>
        </div>
        {copies.length > 0 && (
          <ul className="copy-list">
            {copies.map((copy) => (
              <li key={copy.key}>
                <span className="copy-meta">
                  <span className="copy-name">{copy.name}</span>
                  <span className="copy-sub">
                    partie {NUMBER.format(copy.games)}
                    {copy.elo !== null ? ` · Elo ${NUMBER.format(copy.elo)}` : ''} ·{' '}
                    {COPY_DATE.format(new Date(copy.savedAt))}
                  </span>
                </span>
                <button
                  type="button"
                  className={`copy-restore${confirmRestore === copy.key ? ' is-confirm' : ''}`}
                  aria-label={`Restaurer la copie ${copy.name}`}
                  onClick={() => handleRestore(copy.key)}
                  disabled={busy}
                  title={
                    busy ? 'Mettez l’entraînement en pause avant de restaurer.' : undefined
                  }
                >
                  {confirmRestore === copy.key ? 'Confirmer' : 'Restaurer'}
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>

      <section className="live-card" aria-label="Partie d’entraînement en direct">
        <div className="live-card-head">
          <span>{live?.finished ? 'Dernière partie' : 'Partie en cours'}</span>
          <span className="live-meta">
            {live
              ? live.finished
                ? `N° ${live.number} · terminée`
                : `N° ${live.number} · coup ${live.moveNumber}`
              : 'En attente'}
          </span>
        </div>

        <div className="mini-wrap">
          <MiniBoard
            board={live?.board ?? EMPTY_BOARD}
            lastMove={live?.lastMove ?? null}
            label={liveLabel}
          />
          {!live && (
            <div className="mini-wait">
              <span>La partie commence ici.</span>
            </div>
          )}
        </div>

        <div className="live-foot">
          <span className="live-turn">
            <i className={`turn-stone ${liveTone}`} aria-hidden="true" />
            {liveTurnLabel}
          </span>
          <span className="live-activity" title={activity}>
            {activity}
          </span>
        </div>
      </section>

      <section
        className={`game-log${recent.length === 0 ? ' is-empty' : ''}`}
        aria-label="Dernières parties"
      >
        <div className="game-log-head">
          <span>Dernières parties</span>
          <span className="game-log-mode">Auto-jeu</span>
        </div>

        {recent.length === 0 ? (
          <p className="game-log-empty">Les résultats arrivent ici.</p>
        ) : (
          <ol
            className="game-log-list"
            tabIndex={0}
            aria-label="Résultats des dernières parties"
          >
            {recent.map((entry) => (
              <li key={entry.game}>
                <span className="log-game">Partie {entry.game}</span>
                <i
                  className={`log-dot ${
                    entry.winner === 1
                      ? 'is-black'
                      : entry.winner === 2
                        ? 'is-blue'
                        : 'is-draw'
                  }`}
                  aria-hidden="true"
                />
                <span className="log-text">{entry.text}</span>
              </li>
            ))}
          </ol>
        )}
      </section>

      <p className="credit">Méthode AlphaZero · réseau 2 × {NETWORK_INFO.hidden}</p>
    </div>
  );
}
