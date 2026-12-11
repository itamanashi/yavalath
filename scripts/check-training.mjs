import assert from 'node:assert/strict';
import { createServer } from 'vite';

const server = await createServer({
  server: { middlewareMode: true },
  appType: 'custom',
  logLevel: 'error',
  // No browser client here: skip the dependency pre-scan, which would
  // otherwise keep running while the server closes and print a noisy error.
  optimizeDeps: { noDiscovery: true },
});

try {
  const { BOARD_SIZE, CELLS, RAY, cellIndex, createBoard } = await server.ssrLoadModule(
    '/src/game/yavalath.ts',
  );
  const { SYMMETRIES, SYMMETRY_COUNT } = await server.ssrLoadModule('/src/game/symmetry.ts');
  const { PolicyValueNet } = await server.ssrLoadModule('/src/game/nn.ts');
  const { encodeBoard } = await server.ssrLoadModule('/src/game/encoding.ts');
  const { chooseBotMove } = await server.ssrLoadModule('/src/game/bot.ts');
  const { buildTrainingReport } = await server.ssrLoadModule('/src/train/report.ts');

  assert.equal(SYMMETRY_COUNT, 12, 'six rotations and six reflections');
  assert.equal(SYMMETRIES.length, 12);

  const unique = new Set();
  for (const permutation of SYMMETRIES) {
    assert.equal(permutation.length, BOARD_SIZE, 'a full permutation');
    assert.equal(new Set(permutation).size, BOARD_SIZE, 'a bijection');

    for (let cell = 0; cell < BOARD_SIZE; cell += 1) {
      const mapped = permutation[cell];
      assert.ok(mapped >= 0 && mapped < BOARD_SIZE, 'stays on the board');

      for (let direction = 0; direction < 6; direction += 1) {
        const neighbour = RAY[cell * 6 + direction];
        if (neighbour === -1) continue;

        let kept = false;
        for (let other = 0; other < 6; other += 1) {
          if (RAY[mapped * 6 + other] === permutation[neighbour]) kept = true;
        }
        assert.ok(kept, 'a symmetry keeps neighbours together');
      }
    }

    unique.add(Array.from(permutation).join(','));
  }
  assert.equal(unique.size, 12, 'the 12 permutations are distinct');
  assert.deepEqual(
    Array.from(SYMMETRIES[0]),
    CELLS.map((cell) => cell.index),
    'the first symmetry is the identity',
  );

  const current = new PolicyValueNet().exportWeights();
  assert.equal(current.length, 10);
  assert.equal(current[6].length, 48 * 128, '48-neuron value layer');

  // A checkpoint from the 32-neuron head: same trunk, smaller value tensors.
  const legacy = current.map((weights) => weights.slice());
  legacy[6] = current[6].slice(0, 32 * 128);
  legacy[7] = current[7].slice(0, 32);
  legacy[8] = current[8].slice(0, 32);

  const restored = new PolicyValueNet();
  assert.equal(restored.importWeights(legacy), true, 'legacy weights are accepted');
  assert.equal(restored.migratedFromLegacy, true, 'the migration is reported');

  const upgraded = restored.exportWeights();
  for (let index = 0; index < 6; index += 1) {
    assert.deepEqual(
      Array.from(upgraded[index]),
      Array.from(current[index]),
      'trunk and policy head are copied',
    );
  }
  assert.equal(upgraded[6].length, 48 * 128);
  assert.deepEqual(
    Array.from(upgraded[6].slice(0, 32 * 128)),
    Array.from(legacy[6]),
    'the learned value neurons are kept',
  );

  const empty = createBoard();
  const evaluation = restored.evaluate(encodeBoard(empty, 1, null));
  assert.ok(Number.isFinite(evaluation.value), 'the upgraded net still evaluates');

  const validation = restored.measureBatch([
    {
      x: encodeBoard(empty, 1, null),
      policy: new Float32Array(BOARD_SIZE).fill(1 / BOARD_SIZE),
      value: 0,
    },
  ]);
  assert.ok(Number.isFinite(validation.policyLoss), 'validation policy loss');
  assert.ok(Number.isFinite(validation.valueLoss) && validation.valueLoss >= 0);

  const strict = new PolicyValueNet();
  assert.equal(strict.importWeights(upgraded), true, 'current weights are accepted');
  assert.equal(strict.migratedFromLegacy, false, 'no migration on current weights');

  const botBoard = createBoard();
  assert.equal(
    chooseBotMove(botBoard, 1),
    cellIndex(0, 0),
    'the bot opens at the centre',
  );

  // A gap fill wins with four without ever making a plain three.
  const winBoard = createBoard();
  for (const [q, r] of [
    [-2, 0],
    [-1, 0],
    [1, 0],
  ]) {
    winBoard[cellIndex(q, r)] = 1;
  }
  assert.equal(chooseBotMove(winBoard, 1), cellIndex(0, 0), 'the bot takes a win');

  const blockBoard = createBoard();
  for (const [q, r] of [
    [-2, 0],
    [-1, 0],
    [1, 0],
  ]) {
    blockBoard[cellIndex(q, r)] = 2;
  }
  assert.equal(chooseBotMove(blockBoard, 1), cellIndex(0, 0), 'the bot blocks a win');

  const avoidBoard = createBoard();
  avoidBoard[cellIndex(-1, 0)] = 1;
  avoidBoard[cellIndex(0, 0)] = 1;
  assert.notEqual(
    chooseBotMove(avoidBoard, 1),
    cellIndex(1, 0),
    'the bot refuses to make three in a row',
  );

  const samplePoint = {
    game: 100,
    policyLoss: 1.5,
    valueLoss: 0.4,
    valPolicyLoss: 1.6,
    valValueLoss: 0.45,
    avgLength: 9,
    evalWinRate: 0.7,
    arenaScore: 0.55,
    arenaGamesPlayed: 20,
  };
  const report = buildTrainingReport({
    metrics: {
      games: 100,
      positions: 2048,
      steps: 400,
      policyLoss: 1.5,
      valueLoss: 0.4,
      totalLoss: 1.9,
      evalWinRate: 0.7,
      arenaScore: 0.55,
      arenaGamesPlayed: 20,
      referenceGame: 100,
      arenaPromotions: [100],
      avgLength: 9,
      blackWins: 50,
      blueWins: 50,
      draws: 0,
      line3Losses: 12,
      line3Games: 100,
      line3RecentLosses: 12,
      line3RecentGames: 100,
      lastResult: 'Noir gagne en 9 coups.',
      lastResultWinner: 1,
    },
    points: [samplePoint],
    recent: [],
    speed: 'fast',
    status: 'running',
    checkpoint: null,
  });

  assert.ok(report.includes('validation politique'), 'the report shows the validation loss');
  assert.ok(report.includes('perte_politique_validation'), 'the step table has validation');
  assert.ok(report.includes('score_evaluation'), 'the step table has the new score name');
  assert.ok(report.includes('bot fixe'), 'the report names the evaluation bot');
  assert.ok(report.includes('pertes par coup de 3'), 'the report shows the line3 rate');
  assert.ok(report.includes('12.0 %'), 'the line3 rate is formatted');

  const logIndex = report.indexOf('LOGS — HISTORIQUE PAR PARTIE');
  assert.ok(logIndex > 0, 'the raw log is present');
  assert.ok(!report.slice(logIndex).includes('RÉSULTATS'), 'nothing follows the raw log');
  const reportLines = report.split('\n');
  assert.equal(
    reportLines[reportLines.length - 1],
    '100;1.5000;0.4000;9.00;0.700;0.550;20',
    'the report ends on the last game log row',
  );

  const longRun = Array.from({ length: 1000 }, (_, index) => ({
    ...samplePoint,
    game: index + 1,
    evalWinRate: (index + 1) % 200 === 0 ? 0.7 : null,
    arenaScore: (index + 1) % 100 === 0 ? 0.55 : null,
    arenaGamesPlayed: (index + 1) % 100 === 0 ? 20 : null,
  }));
  const longReport = buildTrainingReport({
    metrics: {
      games: 1000,
      positions: 9000,
      steps: 4000,
      policyLoss: 1.5,
      valueLoss: 0.4,
      totalLoss: 1.9,
      evalWinRate: 0.7,
      arenaScore: 0.55,
      arenaGamesPlayed: 20,
      referenceGame: 1000,
      arenaPromotions: [1000],
      avgLength: 9,
      blackWins: 500,
      blueWins: 500,
      draws: 0,
      line3Losses: 120,
      line3Games: 1000,
      line3RecentLosses: 12,
      line3RecentGames: 100,
      lastResult: 'Noir gagne en 9 coups.',
      lastResultWinner: 1,
    },
    points: longRun,
    recent: [],
    speed: 'fast',
    status: 'running',
    checkpoint: null,
  });
  const longLog = longReport.slice(longReport.indexOf('LOGS — HISTORIQUE PAR PARTIE'));
  const longRows = longLog.split('\n').filter((line) => /^\d+;/.test(line));
  assert.ok(longRows.length < 200, 'the raw log is sampled');
  assert.ok(longRows.length > 100, 'the recent games are kept');
  assert.ok(longRows[longRows.length - 1].startsWith('1000;'), 'the last game is kept');

  console.log('Training checks passed.');
} finally {
  await server.close();
}
