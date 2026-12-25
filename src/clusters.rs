use crate::leaderboard::ROUNDING;

/// Sums over the clusters of the variance that a cluster would add to a score or a difference if its comparisons
/// were independent, if they were perfectly correlated, and as observed.
#[derive(Clone, Copy, Default)]
pub struct Variance {
    /// The sum of the first.
    pub apart: f64,
    /// The sum of the second.
    together: f64,
    /// The sum of the third.
    observed: f64,
    /// The sum of the squares of the first.
    apart_apart: f64,
    /// The sum of the products of the first two.
    apart_together: f64,
    /// The sum of the squares of the second.
    together_together: f64,
}

impl Variance {
    /// Adds a cluster.
    pub fn add(&mut self, apart: f64, together: f64, observed: f64) {
        self.apart += apart;
        self.together += together;
        self.observed += observed;
        self.apart_apart += apart * apart;
        self.apart_together += apart * together;
        self.together_together += together * together;
    }

    /// Adds clusters with one effect, whose sums of such variances and of their squares are in `sums`.
    pub fn add_scaled(&mut self, effect: f64, sums: &Self) {
        let square = effect * effect;
        let fourth = square * square;
        self.apart += square * sums.apart;
        self.together += square * sums.together;
        self.observed += square * sums.observed;
        self.apart_apart += fourth * sums.apart_apart;
        self.apart_together += fourth * sums.apart_together;
        self.together_together += fourth * sums.together_together;
    }

    /// The number of equal clusters worth as much as these, rounded down, but at least 2.
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn effective_number(&self) -> usize {
        // Imbens and Kolesár (2016), <https://doi.org/10.1162/REST_a_00552>, Section 4: the entries of a cluster
        // share one correlation, estimated from the products of their residuals.
        let excess = self.together - self.apart;
        let correlation = if excess > 0.0 {
            ((self.observed - self.apart) / excess).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let total = self.apart + correlation * excess;
        let squares = (1.0 - correlation).powi(2) * self.apart_apart
            + 2.0 * correlation * (1.0 - correlation) * self.apart_together
            + correlation.powi(2) * self.together_together;

        // Carter, Schnepel, and Steigerwald (2017), <https://doi.org/10.1162/REST_a_00639>: clusters that add
        // the variances v are worth (Σv)² / Σv² equal ones; 1e-6 is for rounding errors.
        if squares > 0.0 {
            ((total * total / squares * (1.0 + 1e-6)) as usize).max(2)
        } else {
            2
        }
    }
}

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

/// The number of clusters of the entries of one score, and the number of equal ones worth as much, but at least 2.
pub fn count_clusters(mut entries: Vec<Entry>) -> (usize, usize) {
    // A common factor of the sizes or of the amounts changes nothing but keeps their squares in range.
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
    let mut variance = Variance::default();
    let mut n_clusters = 0;

    for cluster in entries.chunk_by(|a, b| a.cluster == b.cluster) {
        let apart = cluster.iter().map(|entry| entry.size.powi(2)).sum();
        let together = cluster.iter().map(|entry| entry.size).sum::<f64>().powi(2);
        // Residuals that do not vary say nothing about the correlation, so it is taken as perfect.
        let observed = if spread > 0.0 {
            squares / spread * cluster.iter().map(residual).sum::<f64>().powi(2)
        } else {
            together
        };
        variance.add(apart, together, observed);
        n_clusters += 1;
    }

    (n_clusters, variance.effective_number())
}

#[cfg(test)]
mod tests {
    use super::{Entry, count_clusters};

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
        assert_eq!(count(&clusters, &[1.0; 8]), (5, 2));
        // Independent entries: the sizes 4, 1, 1, 1, 1 are worth 8^2 / 20 = 3.2.
        let amounts = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
        assert_eq!(count(&clusters, &amounts), (5, 3));
        assert_eq!(count(&[], &[]), (0, 2));
    }
}
