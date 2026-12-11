import { useEffect, useState } from 'react';
import type { TrainerController } from '../train/useTrainer';
import { useArena } from '../train/useArena';
import { TRAINING_CONFIG } from '../train/config';

const NUMBER = new Intl.NumberFormat('fr-FR');
const PERCENT_ONE = new Intl.NumberFormat('fr-FR', {
  style: 'percent',
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});

const GAME_CHOICES = [20, 50, 100];
const SIMULATIONS = TRAINING_CONFIG.arenaSimulations;

function rateText(value: number | null): string {
  return value === null ? '—' : PERCENT_ONE.format(value);
}

function modelLabel(copy: { name: string; games: number; elo: number | null }): string {
  const elo = copy.elo === null ? '' : ` · Elo ${NUMBER.format(copy.elo)}`;
  return `${copy.name} · ${NUMBER.format(copy.games)} parties${elo}`;
}

interface ArenaDashboardProps {
  trainer: TrainerController;
}

interface MatchChoice {
  keyA: string;
  keyB: string;
  games: number;
}

export default function ArenaDashboard({ trainer }: ArenaDashboardProps) {
  const { copies } = trainer;
  const arena = useArena();
  const [keyA, setKeyA] = useState('');
  const [keyB, setKeyB] = useState('');
  const [games, setGames] = useState(20);
  const [match, setMatch] = useState<MatchChoice | null>(null);

  useEffect(() => {
    setKeyA((current) =>
      copies.some((copy) => copy.key === current) ? current : (copies[0]?.key ?? ''),
    );
  }, [copies]);

  useEffect(() => {
    setKeyB((current) => {
      if (current !== keyA && copies.some((copy) => copy.key === current)) return current;
      return copies.find((copy) => copy.key !== keyA)?.key ?? '';
    });
  }, [copies, keyA]);

  const modelA = copies.find((copy) => copy.key === keyA) ?? null;
  const modelB = copies.find((copy) => copy.key === keyB) ?? null;
  const running = arena.status === 'running';
  const shown = match !== null && match.keyA === keyA && match.keyB === keyB && match.games === games;
  const result = shown ? arena.result : null;
  const played = result?.played ?? 0;
  const score = result && result.played > 0 ? (result.winsA + result.draws / 2) / result.played : null;
  const aRate = result && result.played > 0 ? result.winsA / result.played : null;
  const drawRate = result && result.played > 0 ? result.draws / result.played : null;
  const bRate = result && result.played > 0 ? result.winsB / result.played : null;
  const stoppedEarly = result !== null && !running && result.played < result.total;
  const canStart = keyA !== '' && keyB !== '' && keyA !== keyB;
  const scoreTone = score === null ? '' : score >= 0.5 ? ' is-green' : ' is-red';

  const counts =
    result === null
      ? ''
      : `${result.winsA} ${result.winsA > 1 ? 'victoires A' : 'victoire A'} · ${result.draws} ${
          result.draws > 1 ? 'nuls' : 'nul'
        } · ${result.winsB} ${result.winsB > 1 ? 'victoires B' : 'victoire B'}`;
  const note =
    result === null
      ? running
        ? 'Chargement des modèles…'
        : 'Lancez un match pour comparer les deux modèles.'
      : `${counts}${stoppedEarly ? `. Match arrêté après ${result.played} parties sur ${result.total}.` : ` sur ${result.played} parties.`}`;

  function handleStart() {
    if (running) {
      arena.stop();
      return;
    }
    if (!canStart) return;
    setMatch({ keyA, keyB, games });
    arena.start(keyA, keyB, games);
  }

  return (
    <div className="train-dash arena-dash">
      <div className="train-dash-head">
        <div className="train-dash-title">
          <p className="eyebrow">Arène · modèles enregistrés</p>
          <h2>Quel modèle est le plus fort ?</h2>
          <p className="train-intro">
            Deux copies jouent l’une contre l’autre. Chaque ouverture est jouée deux fois, une
            fois avec chaque couleur. {SIMULATIONS} simulations par coup.
          </p>
        </div>
      </div>

      {copies.length < 2 ? (
        <section className="chart-card" aria-labelledby="arena-empty-title">
          <div className="chart-card-head">
            <div>
              <h3 id="arena-empty-title">Deux modèles sont nécessaires</h3>
              <p>
                Enregistrez au moins deux copies dans « Copies du modèle », à droite, puis
                revenez ici pour lancer un match.
              </p>
            </div>
          </div>
        </section>
      ) : (
        <div className="chart-grid chart-grid--results">
          <section className="chart-card" aria-labelledby="arena-setup-title">
            <div className="chart-card-head">
              <div>
                <h3 id="arena-setup-title">Modèles et parties</h3>
                <p>Le score compte pour le modèle A. Un nul vaut un demi-point.</p>
              </div>
              <strong className="chart-current">
                {running ? `${played} / ${match?.games ?? games}` : `${games} parties`}
              </strong>
            </div>

            <div className="arena-picks">
              <label>
                <span>Modèle A</span>
                <select
                  className="arena-select"
                  value={keyA}
                  onChange={(event) => setKeyA(event.target.value)}
                  disabled={running}
                >
                  {copies.map((copy) => (
                    <option key={copy.key} value={copy.key}>
                      {modelLabel(copy)}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                <span>Modèle B</span>
                <select
                  className="arena-select"
                  value={keyB}
                  onChange={(event) => setKeyB(event.target.value)}
                  disabled={running}
                >
                  {copies.map((copy) => (
                    <option key={copy.key} value={copy.key}>
                      {modelLabel(copy)}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <div className="arena-actions">
              <div
                className="segmented segmented--sm arena-games"
                role="group"
                aria-label="Nombre de parties"
              >
                {GAME_CHOICES.map((count) => (
                  <button
                    key={count}
                    type="button"
                    className={games === count ? 'is-active' : ''}
                    aria-pressed={games === count}
                    onClick={() => setGames(count)}
                    disabled={running}
                  >
                    {count}
                  </button>
                ))}
              </div>
              <button
                type="button"
                className="btn btn-primary"
                onClick={handleStart}
                disabled={!running && !canStart}
              >
                {running ? 'Arrêter' : 'Lancer le match'}
              </button>
            </div>

            {keyA === keyB && (
              <p className="train-error">Choisissez deux modèles différents.</p>
            )}
            {arena.error && <p className="train-error">{arena.error}</p>}
          </section>

          <section className="chart-card" aria-labelledby="arena-result-title">
            <div className="chart-card-head">
              <div>
                <h3 id="arena-result-title">Résultat</h3>
                <p>Score du modèle A, nuls comptés pour un demi-point.</p>
              </div>
              <strong className={`chart-current${scoreTone}`}>{rateText(score)}</strong>
            </div>
            <div
              className="arena-bar"
              role="img"
              aria-label={`${modelA?.name ?? 'Modèle A'} ${rateText(
                aRate,
              )}, nuls ${rateText(drawRate)}, ${modelB?.name ?? 'Modèle B'} ${rateText(bRate)}.`}
            >
              <span className="is-a" style={{ width: `${(aRate ?? 0) * 100}%` }} />
              <span className="is-draw" style={{ width: `${(drawRate ?? 0) * 100}%` }} />
              <span className="is-b" style={{ width: `${(bRate ?? 0) * 100}%` }} />
            </div>
            <div className="vnd-legend arena-legend">
              <span>
                <i className="is-a" aria-hidden="true" /> {modelA?.name ?? 'Modèle A'}{' '}
                <b>{rateText(aRate)}</b>
              </span>
              <span>
                <i className="is-draw" aria-hidden="true" /> Nuls <b>{rateText(drawRate)}</b>
              </span>
              <span>
                <i className="is-b" aria-hidden="true" /> {modelB?.name ?? 'Modèle B'}{' '}
                <b>{rateText(bRate)}</b>
              </span>
            </div>
            <p className="heatmap-note">{note}</p>
          </section>
        </div>
      )}
    </div>
  );
}
