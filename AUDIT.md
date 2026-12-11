# Audit complet — Yavalath

**Date :** 11 décembre 2026  
**Dépôt :** `itamanashi/yavalath` — branche `arena/bbd9df7d-yavalath`, basée sur `7784198`  
**Périmètre :** l'intégralité du code (34 fichiers, ≈ 7 100 lignes), la configuration, les scripts de vérification, le build et le comportement d'exécution.  
**Environnement d'audit :** Node 22.22.3, npm 10.9.8, Vite 7.3.8, React 19.3.1, TypeScript 5.9.3.

---

## 1. Synthèse

Yavalath est un **prototype technique de très bonne facture** : le moteur de jeu est exact, testé et rapide ; l'entraînement AlphaZero en navigateur (réseau politique-valeur, MCTS PUCT, auto-jeu, symétries, arène, checkpoints IndexedDB) est réellement fonctionnel et bien structuré. Le code TypeScript est propre (aucun `any`, aucun `@ts-ignore`, une seule assertion non-null), les dépendances sont minimales et `npm audit` ne signale aucune vulnérabilité.

Les limites ne sont donc pas dans la qualité d'écriture, mais dans **la finition produit et la robustesse** :

1. **Le réseau entraîné n'est jamais utilisé dans l'onglet « Jouer ».** L'adversaire y est un MCTS heuristique indépendant, et il n'existe ni export ni import du modèle. L'utilisateur entraîne donc une IA qu'il ne peut ni affronter ni exporter.
2. **La boucle d'entraînement n'a aucune gestion d'erreur** : une exception dans `runGame` laisse l'interface bloquée sur « En cours » indéfiniment.
3. **Le budget de recherche est très inférieur au nombre de coups légaux** (8 à 48 simulations pour jusqu'à 61 coups) : les cibles de politique sont quasi uniformes sur un sous-ensemble aléatoire de coups et l'ouverture est pratiquement aléatoire.
4. **La reprise sur checkpoint n'est pas validée** et le buffer de rejeu n'est pas persisté ; un checkpoint ancien ou corrompu peut restaurer un état partiel silencieux.
5. **L'accessibilité du plateau reste faible** (cases occupées non focalisables, pas de liste de coups, deux directions hexagonales non mappées au clavier).
6. **Aucun README, aucune licence, aucune CI, aucun lint** pour un dépôt public de cette complexité.

### Note par axe

| Axe | Appréciation | Commentaire |
|---|---|---|
| Moteur de jeu / règles | **Excellent (9/10)** | Exact, testé, rapide, validé par recoupement indépendant |
| IA de jeu (MCTS) | **Bon (7/10)** | Tactiquement saine, mais plafonnée par `MAX_ITERATIONS` et des allocations inutiles |
| Entraînement AlphaZero | **Correct (6/10)** | Fondations justes, budget de recherche trop faible, modèle non exploité |
| Robustesse / reprise | **Fragile (5/10)** | Erreurs silencieuses, schéma non validé, multi-onglets non géré |
| Interface / UX | **Très bon (8/10)** | Soignée, responsive, cohérente ; quelques subtilités |
| Accessibilité | **Insuffisant (4/10)** | Clavier partiel, plateau peu accessible aux lecteurs d'écran |
| Performance | **Correct (6/10)** | Bonne à court terme, coûts qui croissent avec la durée |
| Tests / CI | **Insuffisant (4/10)** | Bons tests de règles, mais pas de CI et des pans entiers non testés |
| Documentation / licence | **Très insuffisant (2/10)** | Ni README ni licence |
| Sécurité / vie privée | **Excellent (9/10)** | Aucun réseau, aucune donnée envoyée, aucune dépendance vulnérable |
| Intégration produit | **Faible (4/10)** | Les deux IA ne se parlent pas, pas d'export de modèle |

### Ce qui a été corrigé pendant l'audit

Trois défauts objectifs d'environnement/outillage ont été corrigés (voir § 8) : accès au serveur de développement, bruit d'erreur de `npm run check`, et exigence de version Node. **Aucune logique de jeu ou d'entraînement n'a été modifiée.**

---

## 2. Méthode

- Lecture intégrale des 34 fichiers (aucun fichier non lu).
- Exécution de `npm ci`, `npm run check`, `npm run build`, `npm audit`.
- Tests dynamiques indépendants, via un harnais temporaire non commité :
  - équivalence des 12 symétries avec les règles sur 6 611 positions ;
  - cohérence de `symmetrySample` avec `encodeBoard` sur les positions permutées ;
  - vérification du signe du gradient sur 400 poids par différences finies ;
  - convergence de l'apprentissage (politique et valeur) ;
  - cohérence des labels de valeur et des politiques en auto-jeu ;
  - légalité et tactique du MCTS (coups gagnants immédiats, coups suicidaires) ;
  - mesures de temps (auto-jeu, arène, évaluation, itérations du MCTS).
- Sondes HTTP sur le serveur de développement (hôte local, hôte étranger).
- Inspection de l'historique Git et du dépôt GitHub (issues, PR, workflows, licence).

---

## 3. État du projet et architecture

```
index.html · vite.config.ts · tsconfig.json · package.json
public/favicon.svg
scripts/check-rules.mjs · scripts/check-training.mjs
src/
  App.tsx                 orchestration du jeu, modes, workers
  components/             Board, MiniBoard, LiveChart, TrainingPanel, TrainingDashboard
  game/                   règles, encodage, symétries, bot, MCTS, réseau, auto-jeu
  train/                  config, types, worker, checkpoint, métriques, rapport, hook React
  styles.css              1 781 lignes
```

**Deux workers indépendants :**

- `ai.worker.ts` → MCTS heuristique utilisé par l'onglet Jouer ;
- `trainer.worker.ts` → auto-jeu, entraînement, arène, évaluation, persistance.

**Flux de données :** `App` → `Board` pour le rendu ; `useTrainer` ↔ `trainer.worker` par messages typés (`TrainCommand` / `TrainerEvent`) ; checkpoints dans IndexedDB (`yavalath-training`, clé `checkpoint`).

**Points d'architecture positifs :** frontière worker/UI nette, moteur de règles sans dépendance DOM, configuration centralisée (`TRAINING_CONFIG`), rapport texte conçu pour l'analyse, garde de génération lors des sauvegardes concurrentes avec une réinitialisation, migration des anciens poids (tête de valeur 32 → 48).

**Point de couche :** `src/game/selfplay.ts` importe `../train/config` (`SEARCH_CONFIG`). La couche « jeu » dépend donc de la couche « entraînement ». À déplacer vers `game/` ou un module partagé.

---

## 4. Vérifications exécutées

| Vérification | Résultat |
|---|---|
| `npm ci` | OK (119 paquets) |
| `npm run check` | **OK** — « Rules checks passed. / Training checks passed. » (sortie désormais propre) |
| `npm run build` (`tsc --noEmit && vite build`) | **OK**, 44 modules |
| `npm audit` | **0 vulnérabilité** (prod + dev) |
| Bundle JS | 267,39 kB — **83,38 kB gzip** |
| Bundle CSS | 22,01 kB — 5,21 kB gzip |
| Workers buildés | 3,22 kB (IA) / 23,11 kB (entraînement) |
| Serveur de dev, hôte local | 200 |
| Serveur de dev, hôte de prévisualisation étranger | **200 avec `YAVALATH_LAN=1`** (403 avant, et 403 par défaut après correction) |
| Symétries vs règles | 6 611 comparaisons, **0 divergence** |
| Signe du gradient | **400/400** cohérents avec les différences finies |
| Auto-jeu (3 parties) | politiques normalisées, labels de valeur exacts, nombre d'exemples = nombre de coups |
| MCTS de jeu | 0 coup illégal, 20/20 coups gagnants immédiats trouvés |
| Recherche d'auto-jeu | 20/20 gains immédiats, 0/20 coup suicidaire |
| Poids du réseau | **212 KiB** (54 174 paramètres Float32) |

---

## 5. Constats détaillés

### 5.1 Produit : le modèle entraîné est une impasse

**Constat majeur.** Le réseau politique-valeur n'est utilisé que dans `trainer.worker.ts` (auto-jeu, arène, évaluation). `App.tsx` ne charge que `game/ai.worker.ts`, qui appelle le MCTS heuristique `chooseMove` de `game/ai.ts`. Aucun message ne transfère les poids vers le thread principal, aucune fonction ne permet de jouer contre le réseau, et il n'existe ni export ni import de fichier modèle. Un utilisateur peut donc entraîner une IA pendant des heures sans jamais pouvoir la mesurer autrement que par les courbes internes.

C'est le décalage le plus important entre la promesse du produit (« L'IA apprend en jouant ») et l'expérience réelle. Recommandations :

- exposer `chooseMove(net, board, simulations)` (recherche PUCT déjà écrite dans `selfplay.ts`) dans un worker « jouer contre le modèle » ;
- ajouter « Exporter le modèle » / « Importer » (JSON ou binaire : `Float32Array[]` + métadonnées + version de schéma) ;
- afficher dans l'onglet Jouer le choix de l'adversaire : *MCTS heuristique* ou *réseau entraîné (partie N)*.

### 5.2 Robustesse de l'entraînement

**5.2.1 Boucle sans gestion d'erreur (majeur).** `trainer.worker.ts:674` lance `void loop(mySession)` sans `try/catch`. Une exception dans `runGame` produit un rejet de promesse non géré : pas de `post({ type: 'error' })`, le worker n'émet pas d'événement `error` pour un rejet asynchrone, et l'interface reste sur « En cours ». Le type `TrainerEvent` `'error'` existe (`types.ts:80`) mais n'est jamais émis. Correction type :

```ts
void loop(mySession).catch((error) => {
  running = false;
  post({ type: 'error', message: `Entraînement interrompu : ${String(error)}` });
  post({ type: 'status', status: 'idle' });
});
```

**5.2.2 Reprise non validée (majeur).** `loadCheckpoint` (`checkpoint.ts:85`) ne vérifie que `weights`, `games`, `points` et `recent`. `restoreCheckpoint` lit ensuite sans garde `saved.lengths` (`trainer.worker.ts:317`), `saved.policyLoss`, `saved.valueLoss`, `saved.blackWins`, `saved.draws`, etc. Un checkpoint incomplet ou altéré provoque une exception **après** l'import des poids et l'affectation de `games`, donc un état partiel sans événement `restored`. `VERSION` reste à `1` alors que le schéma a déjà évolué plusieurs fois (arène, validation, tête de valeur), ce qui rend la détection impossible.

Recommandations : valider tous les champs requis dans `loadCheckpoint`, entourer la restauration d'un `try/catch` qui remet l'état à zéro et notifie l'utilisateur, et incrémenter `VERSION` à chaque changement de schéma avec une migration explicite.

**5.2.3 Checkpoint incompatible silencieusement ignoré (moyen).** Si `net.importWeights(saved.weights)` échoue (architecture différente), `restoreCheckpoint` fait `return` sans message : l'utilisateur voit un modèle neuf et 0 partie, sans explication.

**5.2.4 Deux onglets (moyen).** Deux instances de l'application écrivent la même clé IndexedDB sans verrou ni `BroadcastChannel`. Le dernier écrivain gagne et les progressions alternent. À traiter par un verrou (`navigator.locks`) ou un avertissement multi-onglets.

**5.2.5 Buffer non persisté (moyen, à documenter).** Seuls les poids, métriques et l'ensemble de validation sont sauvegardés. Après rechargement, `buffer` est vide, `positions` retombe à 0 et l'apprentissage attend `minBuffer = 128` nouvelles positions. C'est un compromis raisonnable (le buffer ferait ~40 Mo), mais il n'est expliqué nulle part et la statistique « Positions » surprend.

### 5.3 Qualité de l'auto-jeu (le cœur algorithmique)

**5.3.1 Simulations insuffisantes (majeur).** Avec 61 cases, une ouverture compte 61 coups légaux, mais la configuration démarre à 8 / 24 / 48 simulations (`config.ts:28-32`). Mesuré sur le plateau vide :

| Simulations | Enfants racine visités | Histogramme des visites |
|---|---|---|
| 8 | 6 | 5 coups à 1, 1 coup à 2 |
| 24 | 16 | 9 à 1, 7 à 2 |
| 48 | 31 | 18 à 1, 10 à 2, 3 à 3 |

La cible de politique (`policyFromCounts`) est donc nulle sur 30 à 55 coups et presque uniforme sur les autres : le réseau apprend surtout à imiter un sous-ensemble aléatoire déterminé par les priors. De plus, la température vaut 1 pendant 12 coups (`SEARCH_CONFIG.temperaturePlies`) et `chooseFromCounts` joue proportionnellement aux visites : avec des compteurs de 1, l'ouverture est quasi aléatoire.

Recommandations, par ordre de coût :

1. augmenter franchement les simulations (au minimum ~1,5 × le nombre de coups légaux, par exemple 96 / 160 / 256) ;
2. ou mélanger la cible : `policy = (1-λ)·counts_normalisés + λ·priors`, avec λ décroissant ;
3. ou ajouter un terme de prior dans `chooseFromCounts` quand `total` est faible ;
4. jouer les ouvertures avec un temperature scheduling plus court (4–6 coups).

**5.3.2 Une simulation gaspillée à chaque recherche (moyen).** La première itération ne fait qu'étendre la racine (`selfplay.ts:177-210`) : sur 32 simulations, on mesure 31 visites d'enfants. À 8 simulations, c'est 12 % du budget perdu. Étendre la racine une fois avant la boucle corrige le problème.

**5.3.3 Ouvertures d'arène arbitraires (moyen).** `randomOpening()` (`selfplay.ts:407`) tire deux cases uniformément sur 61, souvent très éloignées, alors que l'auto-jeu ouvert aléatoirement ne représente que 20 % des parties. Les 20 parties d'arène sont donc peu représentatives, et chaque match a une erreur-type d'environ 0,11. La décision de promotion porte heureusement sur une fenêtre de 200 parties (erreur-type ≈ 0,035), ce qui est correct. Restreindre les ouvertures d'arène à une petite zone centrale (ou aux coups joués par le réseau) améliorerait la pertinence.

**5.3.4 `playArenaMatch` ignore la parité demandée (mineur).** `pairs = max(1, floor(games/2))` : demander 1 partie en joue toujours 2. Sans impact avec `arenaGames = 20`, mais l'API est trompeuse.

### 5.4 IA de jeu (onglet Jouer)

**5.4.1 Repli aléatoire silencieux (majeur).** `App.tsx:175-178` arme un chien de garde à 3,1 s qui joue un **coup aléatoire** si le worker n'a pas répondu. Si le worker échoue (`onerror`, ligne 301), `workerRef` passe à `null` et **tous les coups suivants** sont aléatoires après 60 ms, sans message. Sur un appareil lent, ou si l'entraînement sature les cœurs, l'adversaire « Ordinateur » peut donc jouer au hasard sans que l'utilisateur le sache. Recommandations : afficher une erreur, proposer de recharger, et remplacer le repli aléatoire par un coup sûr (gagnant immédiat, sinon blocage, sinon aléatoire) en réutilisant `chooseBotMove`.

**5.4.2 Budget temps partiellement inutilisé (moyen).** `MAX_ITERATIONS = 40_000` (`ai.ts:16`) borne la recherche avant les 1 300 ms : sur une position de milieu de partie, mesuré ≈ 370 ms pour 40 000 itérations, soit 0,9 s de budget non utilisé. Inversement, ce plafond protège les appareils lents. Le rendre dépendant du temps (ou l'augmenter) est préférable.

**5.4.3 Allocations dans les playouts (moyen).** `ai.ts` utilise `evaluateMove` dans `findImmediateWin`, `isLosingMove` et surtout dans la boucle de playout (lignes 54, 63, 81, 106, 178). `evaluateMove` construit des tableaux `behind`/`ahead` et parcourt tout le plateau ; `moveOutcome` fait le même travail sans allocation et est déjà utilisé par l'auto-jeu et le bot. Remplacer `evaluateMove` par `moveOutcome` dans les playouts devrait réduire sensiblement le temps par itération et le GC.

**5.4.4 Mapping clavier partiel (moyen).** `ARROW_DIRECTIONS` (`Board.tsx:27`) ne couvre que 4 des 6 directions hexagonales. Toutes les cases restent atteignables par combinaison, mais ↑ va en haut-droite et ↓ en bas-gauche, sans équivalent haut-gauche/bas-droite. Ajouter par exemple `Shift`+flèches ou les touches `Q/E/A/D`.

**5.4.5 Équilibre du jeu (moyen).** En solo, l'humain est toujours Noir et commence ; il n'y a ni choix de couleur ni règle de la tarte, ce que l'interface assume (« Sans l'échange de couleurs au premier coup »). Pour un jeu à fort avantage au premier joueur, proposer au moins le choix de la couleur (et l'échange au premier coup) est recommandé.

### 5.5 Persistance et performances

**5.5.1 Sauvegardes lourdes et fréquentes (moyen).** `persistCheckpoint` sérialise à chaque fois : les poids courants (212 KiB), les poids de référence (212 KiB), l'ensemble de validation (~250 KiB pour 256 positions) et **tout l'historique `points`**. Avec `checkpointEvery = 5` et `checkpointMinIntervalMs = 3 000`, la cadence atteint ~20 sauvegardes/minute, soit plusieurs centaines de Mo écrits par heure (la clé est écrasée, donc le stockage n'augmente pas, mais le coût CPU/IO et l'usure du disque sont réels). La copie de `points` croît linéairement avec le nombre de parties. Recommandations : sauvegarde toutes les 30–60 s, stockage séparé des points (ou agrégats + fenêtre récente), et sauvegarde de la référence uniquement lors d'une promotion.

**5.5.2 Interface O(n) par partie (moyen).** `useTrainer` fait `setPoints([...current, point])` à chaque partie (`useTrainer.ts:101-107`) et `TrainingDashboard` recalcule `buildMetricSteps(points)`, `buildTimeAxis`, les filtres et toutes les séries à **chaque rendu** (`TrainingDashboard.tsx:81-171`) sans `useMemo`. Le coût par partie est proportionnel au nombre de parties : O(n²) sur la durée. À 10 000 parties, cela reste tolérable ; à 100 000, l'onglet risque de saccader. Un `useMemo` sur `metricSteps` et les séries suffit.

**5.5.3 Coût des évaluations (moyen).** Mesuré à 32 simulations : 20 parties d'arène ≈ 3,3 s, 20 parties contre le bot ≈ 1,8 s. À vitesse « Normale », cela représente environ 10 % du temps d'entraînement (et davantage en « Rapide », où les simulations par coup sont plus faibles). C'est acceptable, mais les évaluations bloquent la boucle d'auto-jeu et devraient être visibles comme telles (l'activité l'indique déjà).

**5.5.4 Débit observé (référence).** Node 22, un thread : ~2,8 parties/s à 24 simulations avec 6 pas d'entraînement par partie, soit ~10 000 parties/heure en théorie. Un navigateur sera plus lent, surtout sur mobile. La mémoire du buffer plafonne autour de 40 Mo (40 000 positions × 976 octets, hors surcoût des objets).

**5.5.5 Métriques approximatives (mineur).** `lengthWindow = 20` : la « durée moyenne » est une moyenne de moyennes glissantes de 20 parties, présentée comme « moyenne par pas de 100 parties ». De même, `positions` exclut l'ensemble de validation (256 positions). Préciser ces définitions dans l'interface ou le rapport.

### 5.6 Accessibilité

- **Cases occupées inaccessibles au clavier et aux lecteurs d'écran** : `Board.tsx:141-143` ne donne `role="button"` et `tabIndex` qu'aux cases jouables. Une case avec une pierre conserve un `aria-label` mais aucun rôle, donc il est ignoré ; impossible de parcourir la position au clavier.
- **Pas de liste de coups** ni d'annonce vocale des coups joués ; le seul repère est le libellé global du SVG.
- **Région `status` bruyante** : le conteneur `status` est annoncé à chaque changement (« L'ordinateur réfléchit », « À vous de jouer »…), ce qui peut saturer un lecteur d'écran.
- **Navigation « Jouer / Entraîner »** : ce sont des onglets, mais ils utilisent `aria-pressed` au lieu de `role="tab"` / `aria-selected` / `aria-controls`.
- **Couleurs** : Noir vs Bleu se distinguent par la luminance, mais rien ne les différencie en niveaux de gris ; ajouter une forme ou un motif sur les pierres.
- **Focus des boutons** : aucun style `:focus-visible` n'est défini pour les boutons, seuls les anneaux par défaut du navigateur subsistent. Acceptable mais incohérent avec le soin apporté au reste.
- **Positif** : `lang="fr"`, libellés ARIA nombreux, `prefers-reduced-motion` respecté, navigation clavier de base, contrastes globalement corrects.

### 5.7 Interface, copie et cohérence

- **Double bouton Démarrer/Pause** : le CTA du tableau de bord est masqué au-delà de 1 000 px (`styles.css:587`), celui du panneau reste visible : pas de doublon à l'écran. Bon point, mais fragile si la media query évolue.
- **Score d'évaluation toujours vert** : `TrainingDashboard.tsx:317` applique `is-green` en dur, même à 0 %. Utiliser une classe conditionnelle comme pour l'arène.
- **Copie ambiguë** : « Aucune stratégie n'est programmée » (tableau de bord) est vrai pour le réseau, mais l'adversaire de l'onglet Jouer est un MCTS écrit à la main ; « Méthode AlphaZero · Leela Chess Zero » suggère à tort que Leela est utilisée. Reformuler.
- **Pas de difficulté ni de temps de réflexion réglable** pour l'IA de jeu ; 1,3 s imposé.
- **Entraînement en arrière-plan** : le `MessageChannel` est explicitement utilisé pour éviter le throttling des onglets masqués ; c'est un choix de débit assumé, mais il consomme CPU/batterie sans avertissement ni option « pause si masqué ».
- **Pas de mode sombre** (non demandé, simple remarque).
- **Responsive** : les points de rupture 1 000 / 760 / 560 px sont cohérents, les hauteurs d'écran faibles sont traitées (`max-height: 850px`), le plateau reste dans la largeur. Sur un portable 1 001 × 600 px, le tableau de bord d'entraînement peut déborder du panneau (pas de `overflow-y` sur `.board-pane--train`), mais la page reste défilable.

### 5.8 Tests, CI, outillage, documentation

- **Tests existants de bonne qualité** : `check-rules.mjs` vérifie 61 cases, la symétrie des rayons, les cas gagnants/perdants/nuls, la précédence du 4 sur le 3, et l'équivalence `moveOutcome`/`evaluateMove` sur 160 parties aléatoires. `check-training.mjs` vérifie les symétries, la migration 32 → 48, le bot, et le rapport.
- **Pans non testés** : `selfplay.search`, `expand`, `chooseFromCounts`, l'arène, `accumulateArenaScore`, `metricSteps`, `timeAxis`, `checkpoint`, le worker d'entraînement, l'interface, la reprise. Plusieurs de ces modules sont purs et faciles à tester.
- **Pas de `npm test`** (seulement `check`), pas de `typecheck` séparé, pas de lint/format (ESLint/Prettier), pas de CI GitHub Actions, aucun workflow (vérifié : `.github` absent).
- **Node ≥ 22.18 requis** : `check-rules.mjs` importe directement un fichier `.ts`, ce qui repose sur le type stripping de Node. Sur Node 20 LTS, le script échoue. Vite 7 exige par ailleurs `^20.19 || >=22.12`. J'ai ajouté `engines.node >= 22.18` pour documenter la contrainte.
- **Pas de README** : ni présentation, ni règles du jeu, ni architecture, ni procédure de lancement, ni explication des métriques. Pour un projet public de 7 000 lignes, c'est le manque le plus visible.
- **Pas de LICENSE** : le dépôt GitHub public n'a aucune licence, ce qui rend la réutilisation légalement ambiguë. (La mention « D'après le jeu de Cameron Browne, 2007 » est présente dans l'interface, ce qui est bien.)
- **Pas de sourcemaps de production**, pas de CSP, pas d'`ErrorBoundary`, pas de `<noscript>`, `theme-color` (#eef0f5) légèrement différent du fond réel (#f5f5f7).

### 5.9 Sécurité et vie privée

Excellents résultats : aucune requête réseau, aucun `fetch`/`WebSocket`, aucun `eval`/`new Function`, aucun `dangerouslySetInnerHTML`, aucun secret, aucune analytics. Les données d'entraînement restent dans IndexedDB, locale au navigateur. `npm audit` est vide. Les seuls points d'attention sont l'absence de CSP (défense en profondeur, facultative pour une app statique) et l'ouverture réseau du serveur de développement. Elle est désactivée par défaut et ne s'active que sur demande avec `YAVALATH_LAN=1` ; dans ce mode, `allowedHosts: true` accepte les hôtes de prévisualisation. Ne pas lancer ce mode sur un réseau non fiable.

### 5.10 Code : dette et finitions

- `nn.ts` : buffer `dpre` écrit mais jamais lu ; `clone()` initialise aléatoirement 54 000 poids avant de les écraser (coût inutile à chaque promotion).
- `types.ts` : `TrainerEvent 'error'` jamais émis ; `TrainerStatus 'pausing'` n'est produit que par l'interface, pas par le worker.
- `config.ts` : `evalOpponent` est écrit en dur (`'bot'`) et la logique de remise à zéro existe mais aucun adversaire alternatif n'est exposé.
- `types.ts:82` : `EMPTY_METRICS` est partagé par référence (`arenaPromotions`), ce qui exposerait la constante à toute mutation future. Utiliser une fabrique `emptyMetrics()`.
- Duplication : `legalMoves` existe dans `bot.ts`, `ai.ts`, `selfplay.ts` et implicitement dans `App.tsx` ; la géométrie SVG (`VIEW_BOX`, `HEX_POINTS`) et les dégradés des pierres sont dupliqués entre `Board.tsx` et `MiniBoard.tsx`.
- `game/selfplay.ts` dépend de `train/config.ts` (inversion de couche).
- Commentaires en anglais, interface et libellés en français : cohérent fonctionnellement, mais à trancher dans un README de contribution.

---

## 6. Tableau des constats priorisés

| ID | Sévérité | Domaine | Constat | Preuve | Effort |
|---|---|---|---|---|---|
| F01 | **Majeur** | Produit | Le réseau entraîné n'est pas jouable et n'est pas exportable | `App.tsx:280`, `trainer.worker.ts`, aucun échange de poids | M |
| F02 | **Majeur** | Robustesse | Boucle d'entraînement sans `try/catch`, statut bloqué sur « En cours » | `trainer.worker.ts:674` | S |
| F03 | **Majeur** | Robustesse | Reprise de checkpoint non validée, `VERSION` figée, état partiel possible | `checkpoint.ts:85`, `trainer.worker.ts:317` | M |
| F04 | **Majeur** | Jeu | Repli aléatoire silencieux de l'IA après timeout ou erreur worker | `App.tsx:175-178, 301` | S |
| F05 | **Majeur** | Algo | 8–48 simulations pour 61 coups, cibles quasi uniformes, ouverture quasi aléatoire | Mesures §5.3, `config.ts:28` | M |
| F06 | **Majeur** | A11y | Cases occupées non focalisables, pas de liste de coups, 4 directions/6 | `Board.tsx:141`, `Board.tsx:27` | M |
| F07 | **Majeur** | Env. | Serveur de dev inaccessible hors localhost, 403 sur l'hôte de prévisualisation | `vite.config.ts` (corrigé) | XS |
| F08 | Moyen | Perf UI | Recalcul O(n) par partie et recopie de `points`, pas de `useMemo` | `TrainingDashboard.tsx:81`, `useTrainer.ts:101` | S |
| F09 | Moyen | Perf/IO | Sauvegardes ~700 KiB toutes les 3 s, `points` entier à chaque fois | `trainer.worker.ts:625`, `config.ts:20` | M |
| F10 | Moyen | Perf | Évaluations ≈ 10 % du temps à vitesse normale (mesuré 3,3 s + 1,8 s) | Mesures §5.5.3 | S |
| F11 | Moyen | Données | Buffer de rejeu non persisté, `positions` retombe à 0, non expliqué | `trainer.worker.ts:230` | S |
| F12 | Moyen | Robustesse | Deux onglets écrasent le même checkpoint sans verrou | `checkpoint.ts:102` | M |
| F13 | Moyen | Robustesse | Checkpoint incompatible ignoré sans message | `trainer.worker.ts:294` | S |
| F14 | Moyen | Algo | `MAX_ITERATIONS` atteint bien avant le budget ; 1 simulation gaspillée à la racine | `ai.ts:16`, `selfplay.ts:177` | S |
| F15 | Moyen | Perf | `evaluateMove` alloue dans les playouts au lieu de `moveOutcome` | `ai.ts:81` | S |
| F16 | Moyen | Algo | Ouvertures d'arène uniformes sur 61 cases ; `playArenaMatch` arrondit | `selfplay.ts:407,425` | S |
| F17 | Moyen | Projet | Ni README, ni licence, ni CI, ni lint, ni `npm test` | Dépôt GitHub | M |
| F18 | Moyen | Tests | Search/selfplay/arène/métriques/checkpoint/worker non testés | `scripts/` | M |
| F19 | Moyen | Jeu | Noir commence toujours, humain toujours Noir, pas de choix de couleur | `App.tsx:164, 316` | M |
| F20 | Mineur | UX | Pas de difficulté ni de temps de réflexion réglable | `App.tsx:16` | S |
| F21 | Mineur | Code | `dpre` mort, `'error'` jamais émis, `evalOpponent` non exposé, tableaux partagés | `nn.ts:98`, `types.ts:80` | S |
| F22 | Mineur | Code | Duplication `legalMoves`, géométrie SVG, dégradés des pierres | `bot.ts`, `ai.ts`, `selfplay.ts`, `Board/MiniBoard` | S |
| F23 | Mineur | Métriques | « Moyenne par pas de 100 » = moyenne de moyennes glissantes de 20 ; `positions` hors validation | `config.ts:11`, `metricSteps.ts` | XS |
| F24 | Mineur | UX | Score d'évaluation toujours vert (`is-green` en dur) | `TrainingDashboard.tsx:317` | XS |
| F25 | Mineur | Web | Pas d'`ErrorBoundary`, `<noscript>`, CSP, sourcemaps ; `theme-color` incohérent | `index.html`, `main.tsx` | S |
| F26 | Mineur | Copie | « Aucune stratégie » et « Leela Chess Zero » ambigus | `TrainingDashboard.tsx:202-206` | XS |
| F27 | Mineur | UX | Entraînement non suspendu quand l'onglet est masqué (choix assumé) | `trainer.worker.ts:76` | S |
| F28 | Mineur | Outillage | `check-rules.mjs` exige Node ≥ 22.18 (type stripping) | `package.json` (corrigé) | XS |
| F29 | Mineur | Archi | `game/selfplay.ts` importe `train/config.ts` | `selfplay.ts:14` | XS |
| F30 | Mineur | Perf | `clone()` initialise un réseau aléatoire avant d'importer les poids | `nn.ts:282` | XS |

> Légende effort : XS < 30 min, S < ½ journée, M ½–2 jours.

---

## 7. Plan d'action recommandé

### Sprint 0 — hygiène (déjà partiellement fait)
1. Corriger l'accès au serveur de dev (fait).
2. Nettoyer la sortie de `npm run check` (fait).
3. Documenter Node ≥ 22.18 (fait) et ajouter `npm test` → `npm run check`, un script `typecheck`, ESLint + Prettier.
4. Ajouter un `README.md` (règles, lancement, architecture, métriques, limites) et une `LICENSE`.
5. Ajouter une CI GitHub Actions : `npm ci`, `npm run check`, `npm run build` sur Node 22.

### Sprint 1 — robustesse (1–2 jours)
1. `try/catch` autour de `loop`, émission de `TrainerEvent 'error'`, statut cohérent (F02).
2. Validation complète du checkpoint + `VERSION` + migration + message si incomplet (F03, F13).
3. Verrou multi-onglets (`navigator.locks`) ou avertissement (F12).
4. Repli de l'IA non aléatoire + message d'erreur visible (F04).
5. Tests unitaires de `metricSteps`, `timeAxis`, `accumulateArenaScore`, `chooseFromCounts`, et un test d'auto-jeu court (F18).

### Sprint 2 — produit (2–4 jours)
1. Jouer contre le réseau entraîné : worker « modèle », transfert des poids, choix de l'adversaire (F01).
2. Export/import du modèle et des métriques (JSON versionné).
3. Choix de la couleur et règle de la tarte (F19).
4. Difficulté / temps de réflexion de l'IA (F20).
5. Clarifier la copie (F26).

### Sprint 3 — qualité algorithmique et performance (3–5 jours)
1. Augmenter les simulations ou mélanger counts et priors ; réduire la température d'ouverture (F05).
2. Étendre la racine avant la boucle ; supprimer `MAX_ITERATIONS` au profit du temps (F14).
3. `moveOutcome` dans les playouts de l'IA (F15).
4. `useMemo` dans le tableau de bord et, si nécessaire, pagination de l'historique ; sauvegardes moins fréquentes et découplées de `points` (F08, F09).

### Sprint 4 — accessibilité (2–3 jours)
1. Rendre toutes les cases découvrables (rôle, focus, libellé) et ajouter une liste de coups.
2. Annonces vocales des coups et du tour ; région `aria-live` dédiée.
3. Onglets ARIA corrects, `:focus-visible` homogène, différenciation des pierres autre que la couleur.
4. Audit avec un lecteur d'écran (NVDA/VoiceOver) et navigation clavier complète.

---

## 8. Corrections appliquées pendant l'audit

### 8.1 Accès au serveur de développement

Le serveur de développement reste sur `127.0.0.1` par défaut. Pour l'ouvrir au réseau local (téléphone, conteneur, prévisualisation distante), il faut le demander explicitement :

```bash
YAVALATH_LAN=1 npm run dev
```

Sous PowerShell : `$env:YAVALATH_LAN='1'; npm run dev`.

`vite.config.ts` lit cette variable et, seulement dans ce cas, écoute sur toutes les interfaces et désactive le contrôle d'hôte :

```ts
const env = loadEnv(mode, '.', 'YAVALATH_');
const lan = env.YAVALATH_LAN === '1';

server: {
  host: lan ? true : '127.0.0.1',
  port: 5173,
  ...(lan ? { allowedHosts: true } : {}),
},
```

Vérifié : sans la variable, le serveur écoute sur `127.0.0.1` et refuse un `Host` étranger (403) ; avec `YAVALATH_LAN=1`, il annonce les adresses réseau et accepte un `Host` de prévisualisation (200). L'accès depuis un autre appareil n'a pas pu être testé dans l'environnement d'audit, où le réseau local est filtré.

### 8.2 Sortie de `npm run check`

`check-training.mjs` fermait le serveur Vite pendant le pré-scan des dépendances, ce qui produisait une longue pile d'erreurs esbuild sur stderr alors que le script réussissait (exit 0), de quoi inquiéter un contributeur et polluer les journaux de CI. Ajout de `optimizeDeps: { noDiscovery: true }` : la sortie est désormais :

```
Rules checks passed.
Training checks passed.
```

### 8.3 Version de Node

Ajout de `"engines": { "node": ">=22.18.0" }` dans `package.json`, car `check-rules.mjs` importe directement un `.ts` (type stripping natif). Le build et les vérifications ont été relancés après ces trois changements : **tous OK**.

Aucun autre fichier n'a été modifié. Les points F01 à F06, F08 à F27 et F29–F30 restent des recommandations.

---

## 9. Annexes

### 9.1 Répartition du code

| Ensemble | Lignes |
|---|---|
| TypeScript / TSX | 4 921 |
| CSS | 1 781 |
| Scripts de vérification | 364 |
| **Total** | **≈ 7 066** |

### 9.2 Mesures de référence (Node 22, un thread ; ordre de grandeur)

| Mesure | Valeur |
|---|---|
| Auto-jeu, 24 simulations | ~249 ms / partie |
| Boucle complète (jeu + 6 pas d'entraînement) | ~2,8 parties/s |
| Arène, 20 parties à 32 simulations | ~3,3 s |
| Évaluation, 20 parties contre le bot | ~1,8 s |
| `chooseMove`, 40 000 itérations | ~370 ms |
| Poids du réseau | 212 KiB (54 174 paramètres) |
| Buffer plein | ~40 Mo (40 000 positions) |

### 9.3 Reproductibilité des vérifications

```bash
npm ci
npm run check     # règles + formation
npm run build     # tsc --noEmit && vite build
npm audit
npm run dev       # http://127.0.0.1:5173
YAVALATH_LAN=1 npm run dev  # accès réseau, sur demande
```

Les tests dynamiques supplémentaires (symétries, gradient, tactique MCTS, débit) ont été exécutés via un harnais temporaire supprimé après usage ; ils ne sont pas commités. Les intégrer à `scripts/` serait une bonne première étape pour F18.

### 9.4 Points positifs à préserver

- Moteur de règles compact, sans allocation superflue dans le chemin chaud (`moveOutcome`), validé par recoupement.
- Séparation nette des responsabilités et typage strict.
- Migration des anciens poids et garde de génération lors des sauvegardes : ce sont des attentions de code expérimenté.
- Rapport texte structuré, pensé pour l'analyse par un agent ou un humain.
- Interface soignée, responsive, avec `prefers-reduced-motion`, navigation clavier et libellés ARIA.
- Aucune dépendance au-delà de React, aucun appel réseau, données locales.
