use std::collections::BTreeMap;

use ndarray::{Array2, Axis};

use crate::error::Error;
use crate::leaderboard::ROUNDING;
use crate::linalg::inverse;
use crate::utils::separation;

/// What an item adds to a score that is the sum of the amounts over the sum of the sizes.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    /// The cluster of the item.
    pub cluster: usize,
    /// The size of the item, positive.
    pub size: f64,
    /// The amount of the item.
    pub amount: f64,
}

/// The variance that a cluster would add to a score.
struct Added {
    /// If its items were independent.
    apart: f64,
    /// If they were perfectly correlated.
    together: f64,
    /// As observed.
    observed: f64,
}

/// The number of clusters of the entries of one score, and the number of equal ones worth as much, rounded down.
///
/// The second number is only for warnings. The entries are first divided by the largest ones, which changes nothing but
/// keeps their squares in range.
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn count_clusters(mut entries: Vec<Entry>) -> (usize, usize) {
    let largest = |value: fn(&Entry) -> f64| {
        let largest = entries.iter().fold(0.0, |max, entry| value(entry).max(max));
        if largest > 0.0 { largest } else { 1.0 }
    };
    let (size, amount) = (
        largest(|entry| entry.size),
        largest(|entry| entry.amount.abs()),
    );

    for entry in &mut entries {
        entry.size /= size;
        entry.amount /= amount;
    }

    entries.sort_by_key(|entry| entry.cluster);
    let total: f64 = entries.iter().map(|entry| entry.size).sum();
    let mean = entries.iter().map(|entry| entry.amount).sum::<f64>() / total;
    let residual = |entry: &Entry| {
        let residual = entry.amount - mean * entry.size;
        if residual.abs() <= ROUNDING {
            0.0
        } else {
            residual
        }
    };
    let spread: f64 = entries.iter().map(|entry| residual(entry).powi(2)).sum();
    let squares: f64 = entries.iter().map(|entry| entry.size.powi(2)).sum();

    // Imbens and Kolesár (2016), <https://doi.org/10.1162/REST_a_00552>, Section 4: the entries of a cluster
    // share one correlation, estimated from the products of their residuals; MacKinnon et al. (2023),
    // <https://doi.org/10.1016/j.jeconom.2022.04.001>, Section 7: the worst case is 1, taken here when the residuals
    // do not vary.
    let clusters: Vec<Added> = entries
        .chunk_by(|a, b| a.cluster == b.cluster)
        .map(|cluster| {
            let together = cluster.iter().map(|entry| entry.size).sum::<f64>().powi(2);
            Added {
                apart: cluster.iter().map(|entry| entry.size.powi(2)).sum(),
                together,
                observed: if spread > 0.0 {
                    squares / spread * cluster.iter().map(residual).sum::<f64>().powi(2)
                } else {
                    together
                },
            }
        })
        .collect();
    let excess: f64 = clusters
        .iter()
        .map(|added| added.together - added.apart)
        .sum();
    let correlation = if excess > 0.0 {
        let observed: f64 = clusters
            .iter()
            .map(|added| added.observed - added.apart)
            .sum();
        (observed / excess).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let added = clusters
        .iter()
        .map(|added| correlation.mul_add(added.together - added.apart, added.apart));
    let (sum, squares) = added.fold((0.0, 0.0), |(sum, squares), added| {
        (sum + added, squares + added * added)
    });

    // Carter, Schnepel, and Steigerwald (2017), <https://doi.org/10.1162/REST_a_00639>: clusters that add
    // the variances v are worth (Σv)² / Σv² equal ones; 1e-6 is for rounding errors.
    let effective = if squares > 0.0 {
        (sum * sum / squares * (1.0 + 1e-6)) as usize
    } else {
        0
    };

    (clusters.len(), effective)
}

/// The number of equal clusters worth as much as those that decide the difference of every two of `n` elements.
///
/// The comparisons are the elements and the cluster of each. The difference is that of the least-squares scores from
/// the comparisons, each counted once, with independent errors, so the number depends only on who was compared with whom.
/// It is only for warnings. It is infinite for elements that are not connected by comparisons, and for all of them when
/// none can be below `enough`.
///
/// # Errors
///
/// Returns an error if the inverse of the information does not exist, which cannot happen for valid elements.
pub fn count_linking_clusters(
    comparisons: &[(usize, usize, usize)],
    n: usize,
    enough: usize,
) -> Result<Array2<f64>, Error> {
    let mut effective = Array2::from_elem((n, n), f64::INFINITY);
    let mut information = laplacian(n, comparisons.iter().map(|&(x, y, _)| (x, y)));
    let connected = separation(
        &information
            .mapv(|value| if value == 0.0 { 0.0 } else { 1.0 })
            .view(),
    );

    // Adding a constant to the scores of connected elements changes no difference, and makes the inverse exist.
    for group in &connected {
        for &i in group {
            for &j in group {
                information[[i, j]] += 1.0;
            }
        }
    }

    let inverse = inverse(&information.view())?;
    let mut clusters: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();

    for &(x, y, cluster) in comparisons {
        clusters
            .entry(cluster)
            .or_default()
            .push((x.min(y), x.max(y)));
    }

    // MacKinnon et al. (2023), <https://doi.org/10.1016/j.jeconom.2022.04.001>, Section 7: the leverage of a cluster.
    // By the inequality of Cauchy and Schwarz, it is at least the share of the cluster in the variance of any difference.
    let leverage = |pairs: &Vec<(usize, usize)>| -> f64 {
        pairs
            .iter()
            .map(|&(x, y)| inverse[[x, x]] + inverse[[y, y]] - 2.0 * inverse[[x, y]])
            .sum()
    };

    if clusters.values().map(leverage).fold(0.0, f64::max) * enough as f64 <= 1.0 {
        return Ok(effective);
    }

    let mut kinds: BTreeMap<Vec<(usize, usize)>, f64> = BTreeMap::new();

    for mut pairs in clusters.into_values() {
        pairs.sort_unstable();
        *kinds.entry(pairs).or_default() += 1.0;
    }

    let mut total = Array2::<f64>::zeros((n, n));
    let mut squares = Array2::<f64>::zeros((n, n));

    // Carter, Schnepel, and Steigerwald (2017), <https://doi.org/10.1162/REST_a_00639>: clusters that add
    // the variances v are worth (Σv)² / Σv² equal ones.
    for (pairs, times) in kinds {
        let mut elements: Vec<usize> = pairs.iter().copied().flat_map(<[usize; 2]>::from).collect();
        elements.sort_unstable();
        elements.dedup();
        let position = |element| elements.partition_point(|&other| other < element);
        let own = laplacian(
            elements.len(),
            pairs.iter().map(|&(x, y)| (position(x), position(y))),
        );
        let effects = inverse.select(Axis(1), &elements);
        let shares = effects.dot(&own).dot(&effects.t());

        for ((i, j), &share) in shares.indexed_iter() {
            let added = (shares[[i, i]] + shares[[j, j]] - 2.0 * share).max(0.0);
            total[[i, j]] += times * added;
            squares[[i, j]] += times * added * added;
        }
    }

    for group in &connected {
        for &i in group {
            for &j in group {
                if squares[[i, j]] > 0.0 {
                    effective[[i, j]] = total[[i, j]].powi(2) / squares[[i, j]];
                }
            }
        }
    }

    Ok(effective)
}

/// The Laplacian of the graph of the comparisons, which is their information about the scores.
fn laplacian(n: usize, pairs: impl Iterator<Item = (usize, usize)>) -> Array2<f64> {
    let mut matrix = Array2::zeros((n, n));

    for (x, y) in pairs {
        matrix[[x, y]] -= 1.0;
        matrix[[y, x]] -= 1.0;
        matrix[[x, x]] += 1.0;
        matrix[[y, y]] += 1.0;
    }

    matrix
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;
    use ndarray::Array1;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    use super::{Entry, count_clusters, count_linking_clusters, laplacian};
    use crate::linalg::inverse;

    fn count(clusters: &[usize], amounts: &[f64]) -> (usize, usize) {
        let entries = clusters.iter().zip(amounts);
        count_clusters(
            entries
                .map(|(&cluster, &amount)| Entry {
                    cluster,
                    size: 1.0,
                    amount,
                })
                .collect(),
        )
    }

    #[test]
    fn test_count_clusters() {
        // Equal clusters, whatever the amounts, and entries without clusters.
        assert_eq!(
            count(&[0, 1, 2, 0, 1, 2], &[1.0, 5.0, 2.0, 0.0, 1e300, 3.0]),
            (3, 3)
        );
        assert_eq!(count(&[4, 3, 2, 1], &[1.0, 0.0, 0.0, 1.0]), (4, 4));
        // Copies: the squared sizes 16, 1, 1, 1, 1 are worth 20^2 / 260 = 1.5 equal clusters.
        let clusters = [0, 0, 0, 0, 1, 2, 3, 4];
        assert_eq!(count(&clusters, &[1.0; 8]), (5, 1));
        // Independent entries: the sizes 4, 1, 1, 1, 1 are worth 8^2 / 20 = 3.2.
        let amounts = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
        assert_eq!(count(&clusters, &amounts), (5, 3));
        assert_eq!(count(&[], &[]), (0, 0));
    }

    #[test]
    fn test_linking_clusters_are_those_of_the_differences() {
        let mut rng = StdRng::seed_from_u64(0);

        for _ in 0..100 {
            let (n, total) = (rng.random_range(4..60), 5);
            // The first comparisons connect all the elements.
            let comparisons: Vec<(usize, usize, usize)> = (0..n)
                .map(|k| {
                    let x = if k < 4 { k } else { rng.random_range(0..total) };
                    let step = if k < 4 { 1 } else { rng.random_range(1..total) };
                    (x, (x + step) % total, rng.random_range(0..40))
                })
                .collect();
            let information = laplacian(total, comparisons.iter().map(|&(x, y, _)| (x, y))) + 1.0;
            let inverse = inverse(&information.view()).unwrap();
            let effective = count_linking_clusters(&comparisons, total, 30).unwrap();

            for ((i, j), &actual) in effective.indexed_iter() {
                let scores = &inverse.row(i) - &inverse.row(j);
                let mut added = Array1::<f64>::zeros(40);

                for &(x, y, cluster) in &comparisons {
                    added[cluster] += (scores[x] - scores[y]).powi(2);
                }

                let expected = added.sum().powi(2) / added.dot(&added);

                if i == j {
                    assert!(actual.is_infinite());
                } else if actual.is_infinite() {
                    assert!(expected >= 30.0 - 1e-6);
                } else {
                    assert_relative_eq!(actual, expected, max_relative = 1e-9);
                }
            }
        }

        let apart = count_linking_clusters(&[(0, 1, 0), (2, 3, 1)], 4, 30).unwrap();
        assert_relative_eq!(apart[[0, 1]], 1.0, max_relative = 1e-9);
        assert!(apart[[1, 2]].is_infinite());
        assert!(count_linking_clusters(&[], 0, 30).unwrap().is_empty());
    }
}
