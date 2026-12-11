const NUMBER = new Intl.NumberFormat('fr-FR');
const PERCENT = new Intl.NumberFormat('fr-FR', {
  style: 'percent',
  maximumFractionDigits: 0,
});
const PERCENT_ONE = new Intl.NumberFormat('fr-FR', {
  style: 'percent',
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});

/** Score against the fixed bot at which the bot stops being a useful test. */
export const BOT_CEILING = 0.98;
/** The loss is flat when it drops less than 2 % over the last tenth. */
export const LOSS_PLATEAU = 0.02;
/** Elo is flat when the last ten matches move it less than 40 points. */
export const ELO_PLATEAU = 40;
/** Below this many games, the signals are too young to judge. */
export const ADVICE_MIN_GAMES = 2_000;

export type AdviceKind = 'wait' | 'continue' | 'stop';

export interface AdviceInput {
  games: number;
  /** Smoothed win rate against the fixed bot, 0–1. */
  botRate: number | null;
  /** Smoothed total loss now, and about 10 % of the run earlier. */
  loss: number | null;
  lossBefore: number | null;
  /** Elo now, and ten arena matches earlier. */
  elo: number | null;
  eloBefore: number | null;
}

export interface Advice {
  kind: AdviceKind;
  title: string;
  reason: string;
  signals: string[];
}

function percentOne(value: number): string {
  return PERCENT_ONE.format(value);
}

function signed(value: number): string {
  return `${value >= 0 ? '+' : '-'}${NUMBER.format(Math.abs(value))}`;
}

/**
 * Short training advice from three signals: the fixed bot score, the loss
 * trend over the last tenth of the run, and the Elo trend over the last ten
 * arena matches. Flat signals mean the next gains will be small.
 */
export function buildAdvice(input: AdviceInput): Advice {
  const { games, botRate, loss, lossBefore, elo, eloBefore } = input;

  const lossDrop =
    loss !== null && lossBefore !== null && lossBefore > 0
      ? (lossBefore - loss) / lossBefore
      : null;
  const eloGain = elo !== null && eloBefore !== null ? elo - eloBefore : null;

  const signals: string[] = [];
  signals.push(
    botRate === null
      ? 'Bot fixe : pas encore de test.'
      : `Bot fixe battu à ${percentOne(botRate)} · plafond ${PERCENT.format(
          BOT_CEILING,
        )}.`,
  );
  signals.push(
    lossDrop === null
      ? 'Perte : pas encore de mesure.'
      : `Perte ${lossDrop >= 0 ? 'en baisse de' : 'en hausse de'} ${percentOne(
          Math.abs(lossDrop),
        )} sur les 10 % dernières parties · plateau sous ${PERCENT.format(LOSS_PLATEAU)}.`,
  );
  signals.push(
    eloGain === null
      ? 'Elo : pas encore assez de matchs.'
      : `Elo ${signed(eloGain)} pts sur les 10 derniers matchs · plateau sous ${NUMBER.format(
          ELO_PLATEAU,
        )} pts.`,
  );

  const botDone = botRate !== null && botRate >= BOT_CEILING;
  const lossDone = lossDrop !== null && lossDrop < LOSS_PLATEAU;
  const eloDone = eloGain !== null && Math.abs(eloGain) < ELO_PLATEAU;

  if (games < ADVICE_MIN_GAMES) {
    return {
      kind: 'wait',
      title: 'Attendre encore',
      reason: `La recommandation arrive après ${NUMBER.format(ADVICE_MIN_GAMES)} parties.`,
      signals,
    };
  }

  if (botDone && lossDone && eloDone) {
    return {
      kind: 'stop',
      title: 'Arrêter l’entraînement',
      reason:
        'Les trois signaux sont à plat : bot fixe au plafond, perte stable et Elo stable. Les prochains gains seront faibles.',
      signals,
    };
  }

  let reason: string;
  if (lossDrop !== null && !lossDone) {
    reason = `La perte baisse encore de ${percentOne(
      Math.abs(lossDrop),
    )} sur les 10 % dernières parties.`;
  } else if (eloGain !== null && !eloDone) {
    reason = `L’Elo gagne encore ${signed(eloGain)} points sur les 10 derniers matchs.`;
  } else if (botRate !== null && !botDone) {
    reason = `Le bot fixe n’est encore battu qu’à ${percentOne(
      botRate,
    )} : il reste de la marge.`;
  } else {
    reason = 'Certaines mesures manquent encore : la recommandation se précisera.';
  }

  return { kind: 'continue', title: 'Continuer l’entraînement', reason, signals };
}
