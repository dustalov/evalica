/** What must and must not compile against the types of the package: make js */
import {
    type Finding,
    Method,
    type RankIntervals,
    Winner,
    alpha,
    bootstrap,
    bradleyTerry,
    covariance,
    judgeCheck,
    leaderboard,
    lint,
    matrices,
    pairwiseScores,
    rankIntervals,
    rankIntervalsFromCovariance,
} from "evalica";

const xs = [0, 1, 0, 1];
const ys = new Uint32Array([1, 2, 2, 0]);
const winners = [Winner.X, Winner.Y, Winner.Draw, Winner.X];

export const scores: Float64Array = bradleyTerry(xs, ys, winners, 3).scores;
export const iterations: number | undefined = bradleyTerry(xs, ys, winners, 3, { smoothing: 1, tieWeight: 0.5 }).iterations;

export const wins: Float64Array = matrices(xs, ys, winners, 3, { weights: [1, 1, 1, 2] }).winMatrix;
export const probabilities: Float64Array = pairwiseScores(scores);

const fit = covariance(Method.newman({ tolerance: 1e-9 }), xs, ys, winners, 3, { clusters: [0, 1, 2, 3] });
export const rankLow = fit.rankIntervals({ simultaneous: false }).rankLow;
export const rankHigh = rankIntervalsFromCovariance(fit.scores, fit.cov, { nClusters: fit.nClusters }).rankHigh;

const draws = bootstrap(Method.elo({ k: 32 }), xs, ys, winners, 3, { randomState: 0n, bootstrapMethod: "basic" });
export const better = rankIntervals(draws.scores, draws.distribution).better;
export const settled = () => rankIntervals(draws.scores, draws.distribution, { test: "percentile", nClusters: 4 }).better;
export const own = () => draws.rankIntervals({ test: "percentile", simultaneous: false }).better;

export const board: RankIntervals = leaderboard([1, 0, null, 1], 2, 2, { human: [1, 0, null, null], simultaneous: false });

export const passed: boolean = judgeCheck([1, 0], [1, 0, 1, null], 2, { scoring: "neg_rmse", minItems: 2 }).passed;

export const findings: Finding[] = [...lint.comparisons(xs, ys, winners, 3), ...lint.scores([1, 0, null, 1], 2, 2)];
export const agreement: number = alpha([0, 0, 1, 1], [1, 2], 2, 2, { distance: "ordinal" }).alpha;
export const custom: number = alpha([0, 0, 1, 1], [1, 2], 2, 2, { distance: (left, right) => Math.abs(left - right) }).alpha;

// @ts-expect-error: an unknown option
bradleyTerry(xs, ys, winners, 3, { smothing: 1 });
// @ts-expect-error: a covariance has no draws
rankIntervalsFromCovariance(fit.scores, fit.cov, { test: "percentile" });
// @ts-expect-error: an unknown distance
alpha([0, 0, 1, 1], [1, 2], 2, 2, { distance: "cosine" });
// @ts-expect-error: a distance that is not a number
alpha([0, 0, 1, 1], [1, 2], 2, 2, { distance: () => "1" });
// @ts-expect-error: names instead of indices
bradleyTerry(["a"], ["b"], [Winner.X], 2);
