use crate::float_text::{Precision, shortest};
use crate::table::Column;

const BASIS_POINTS: [f64; 9] = [0., 668., 1587., 3085., 5000., 6915., 8413., 9332., 10000.];
const WIDTH: usize = BASIS_POINTS.len();

#[derive(Clone)]
pub(crate) struct Observation {
    pub buckets: Vec<[f64; 3]>,
    pub time: f64,
    pub relative: f64,
    /// Format of a float source that the bucket values widen, if any.
    pub source: Option<Precision>,
}

fn sum_counts(buckets: &[[f64; 3]]) -> f64 {
    if buckets.len() < 8 {
        return buckets.iter().fold(-0.0, |sum, bucket| sum + bucket[2]);
    }
    if buckets.len() > 128 {
        let midpoint = (buckets.len() / 2) & !7;
        let (left, right) = buckets.split_at(midpoint);
        return sum_counts(left) + sum_counts(right);
    }
    let mut groups = buckets.chunks_exact(8);
    let mut lanes = std::array::from_fn::<_, 8, _>(|lane| buckets[lane][2]);
    groups.next();
    for group in groups.by_ref() {
        for (sum, bucket) in lanes.iter_mut().zip(group) {
            *sum += bucket[2];
        }
    }
    let sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    groups
        .remainder()
        .iter()
        .fold(sum, |sum, bucket| sum + bucket[2])
}

fn search_right(weights: &[f64], point: f64) -> usize {
    let (mut low, mut high) = (0, weights.len());
    while low < high {
        let mid = low + (high - low) / 2;
        let weight = weights[mid];
        if weight.is_nan() || point < weight {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    low
}

fn compress(buckets: &[[f64; 3]], weights: &mut Vec<f64>) -> [f64; WIDTH] {
    let Some(first) = buckets.first() else {
        return [0.0; WIDTH];
    };
    let lowest = first[0];
    let highest = buckets[buckets.len() - 1][1];
    let total = sum_counts(buckets);
    let divisor = if total == 0.0 { 1.0 } else { total };
    let scaled = |count| count * BASIS_POINTS[WIDTH - 1] / divisor;
    weights.clear();
    weights.reserve(buckets.len());
    let mut cumulative = scaled(first[2]);
    weights.push(cumulative);
    for bucket in &buckets[1..] {
        cumulative += scaled(bucket[2]);
        weights.push(cumulative);
    }

    let mut values = [highest; WIDTH];
    for (value, point) in values.iter_mut().zip(BASIS_POINTS) {
        let index = search_right(weights, point);
        if index == weights.len() {
            break;
        }
        let before = if index == 0 { 0.0 } else { weights[index - 1] };
        let left = if index == 0 || before == 0.0 {
            lowest
        } else {
            let previous = buckets[index - 1][1];
            if lowest > previous { lowest } else { previous }
        };
        let edge = buckets[index][1];
        let right = if highest < edge { highest } else { edge };
        *value = left + (point - before) / (weights[index] - before) * (right - left);
    }
    values
}

fn metadata(
    step: i64,
    epoch: f64,
    times: Vec<f64>,
    relative: Vec<f64>,
    extra: usize,
) -> Vec<Column> {
    let rows = times.len();
    let mut columns = Vec::with_capacity(4 + extra);
    columns.extend([
        Column::Int("step", vec![step; rows]),
        Column::Float("epoch", vec![epoch; rows]),
        Column::Float("wall_time", times),
        Column::Float("relative_time", relative),
    ]);
    columns
}

pub(crate) fn tables(
    step: i64,
    epoch: Option<i64>,
    observations: &[Observation],
) -> [Vec<Column>; 2] {
    let histogram_rows = observations.iter().map(|item| item.buckets.len()).sum();
    let distribution_rows = observations.len() * WIDTH;
    let mut histogram_time = Vec::with_capacity(histogram_rows);
    let mut histogram_relative = Vec::with_capacity(histogram_rows);
    let mut left = Vec::with_capacity(histogram_rows);
    let mut right = Vec::with_capacity(histogram_rows);
    let mut count = Vec::with_capacity(histogram_rows);
    let mut distribution_time = Vec::with_capacity(distribution_rows);
    let mut distribution_relative = Vec::with_capacity(distribution_rows);
    let mut percentile = Vec::with_capacity(distribution_rows);
    let mut value = Vec::with_capacity(distribution_rows);
    let percentiles = BASIS_POINTS.map(|point| point / 100.0);
    let mut weights = Vec::new();
    for item in observations {
        for &[l, r, n] in &item.buckets {
            histogram_time.push(item.time);
            histogram_relative.push(item.relative);
            left.push(l);
            right.push(r);
            count.push(n);
        }
        distribution_time.extend([item.time; WIDTH]);
        distribution_relative.extend([item.relative; WIDTH]);
        percentile.extend(percentiles);
        value.extend(compress(&item.buckets, &mut weights));
    }
    let epoch = epoch.map_or(f64::NAN, |epoch| epoch as f64);
    let mut histogram = metadata(step, epoch, histogram_time, histogram_relative, 3);
    histogram.extend([
        Column::Float("bucket_left", left),
        Column::Float("bucket_right", right),
        Column::Float("count", count),
    ]);
    let mut distribution = metadata(step, epoch, distribution_time, distribution_relative, 2);
    distribution.extend([
        Column::Float("percentile", percentile),
        Column::Float("value", value),
    ]);
    [histogram, distribution]
}

/// Return the histogram columns for text, where a bucket of a narrower float
/// source has the shortest digits of its format; None if no bucket has one.
pub(crate) fn text(histogram: &[Column], observations: &[Observation]) -> Option<Vec<Column>> {
    if observations.iter().all(|item| item.source.is_none()) {
        return None;
    }
    let sources: Vec<Option<Precision>> = observations
        .iter()
        .flat_map(|item| std::iter::repeat_n(item.source, item.buckets.len()))
        .collect();
    let digits = |values: &[f64]| {
        values
            .iter()
            .zip(&sources)
            .map(|(&value, source)| source.map_or(value, |precision| shortest(value, precision)))
            .collect()
    };
    let columns = histogram.iter().map(|column| match column {
        Column::Float(name @ ("bucket_left" | "bucket_right" | "count"), values) => {
            Column::Float(name, digits(values))
        }
        column => column.clone(),
    });
    Some(columns.collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_compressed(buckets: &[[f64; 3]], expected: [f64; WIDTH]) {
        for (actual, expected) in compress(buckets, &mut Vec::new()).into_iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 1e-12
                    || actual == expected
                    || (actual.is_nan() && expected.is_nan()),
                "expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn compression_matches_reference_edges() {
        assert_compressed(&[], [0.0; WIDTH]);
        assert_compressed(&[[0., 1., 0.], [1., 2., 0.]], [2.0; WIDTH]);
        assert_compressed(
            &[[-2., -1., 0.], [-1., 0., 0.], [0., 1., 3.], [1., 4., 1.]],
            [-2., -1.7328, -1.3652, -0.766, 0., 0.766, 2.0956, 3.1984, 4.],
        );
        assert_compressed(
            &[[0., 1., 1.], [1., 2., 0.], [2., 3., 1.]],
            [0., 0.1336, 0.3174, 0.617, 2., 2.383, 2.6826, 2.8664, 3.],
        );
        assert_compressed(
            &[[1.5, 1., 1.], [1., 2., 1.]],
            [1.5, 1.4332, 1.3413, 1.1915, 1.5, 1.6915, 1.8413, 1.9332, 2.],
        );
        assert_compressed(
            &[[0., 3., 1.], [1., 2., 1.]],
            [0., 0.2672, 0.6348, 1.234, 3., 2.617, 2.3174, 2.1336, 2.],
        );
    }

    #[test]
    fn duplicate_limits_retain_f64_precision() {
        assert_eq!(
            compress(
                &[[0., 1., 0.3], [1., 1., 2.], [1., 3., 2.]],
                &mut Vec::new()
            ),
            [
                0.,
                0.9574666666666666,
                1.,
                1.,
                1.,
                1.6734499999999999,
                2.31759,
                2.7127600000000003,
                3.
            ]
        );
    }

    #[test]
    fn compression_preserves_nonfinite_reference_behavior() {
        for nonfinite in [f64::NAN, f64::INFINITY] {
            assert_compressed(&[[0., 1., nonfinite], [1., 2., 1.]], [f64::NAN; WIDTH]);
            let mut expected = [nonfinite; WIDTH];
            expected[..4].copy_from_slice(&[0., 0.2004, 0.47609999999999997, 0.9255]);
            assert_compressed(&[[0., 1., 1.], [1., nonfinite, 2.]], expected);
        }
    }

    #[test]
    fn compression_searches_nonmonotonic_weights_without_sorting() {
        assert_compressed(
            &[[0., 1., 1.], [1., 2., -2.], [2., 3., 2.]],
            [
                2.5, 2.5334, 2.57935, 2.65425, 2.75, 2.84575, 2.92065, 2.9666, 3.,
            ],
        );
    }

    #[test]
    fn count_sum_uses_pairwise_grouping() {
        let counts = [1e16, 1., -1e16, 1., 1., 1., 1., 1.];
        assert_eq!(sum_counts(&counts.map(|count| [0., 1., count])), 4.0);
    }

    fn assert_column(column: &Column, name: &str, expected: &[f64]) {
        let Column::Float(key, actual) = column else {
            panic!("expected floating-point column {name}");
        };
        assert_eq!(*key, name);
        assert_eq!(actual.len(), expected.len());
        for (&actual, &expected) in actual.iter().zip(expected) {
            assert!(actual == expected || (actual.is_nan() && expected.is_nan()));
        }
    }

    #[test]
    fn tables_keep_each_observations_metadata_and_column_order() {
        let step = i64::MAX;
        let [histogram, distribution] = tables(
            step,
            None,
            &[
                Observation {
                    buckets: vec![[0., 1., 0.], [1., 2., 0.]],
                    time: 20.5,
                    relative: 0.,
                    source: None,
                },
                Observation {
                    buckets: vec![[4., 7., 0.]],
                    time: 45.5,
                    relative: 25.,
                    source: None,
                },
            ],
        );
        assert_eq!(histogram.len(), 7);
        assert_eq!(distribution.len(), 6);
        for (columns, rows) in [(&histogram, 3), (&distribution, 18)] {
            assert!(
                matches!(&columns[0], Column::Int("step", values) if *values == vec![step; rows])
            );
            assert_column(&columns[1], "epoch", &vec![f64::NAN; rows]);
        }
        assert_column(&histogram[2], "wall_time", &[20.5, 20.5, 45.5]);
        assert_column(&histogram[3], "relative_time", &[0., 0., 25.]);
        assert_column(&histogram[4], "bucket_left", &[0., 1., 4.]);
        assert_column(&histogram[5], "bucket_right", &[1., 2., 7.]);
        assert_column(&histogram[6], "count", &[0.; 3]);
        assert_column(
            &distribution[2],
            "wall_time",
            &[[20.5; WIDTH], [45.5; WIDTH]].concat(),
        );
        assert_column(
            &distribution[3],
            "relative_time",
            &[[0.; WIDTH], [25.; WIDTH]].concat(),
        );
        let percentages = [0., 6.68, 15.87, 30.85, 50., 69.15, 84.13, 93.32, 100.];
        assert_column(
            &distribution[4],
            "percentile",
            &[percentages, percentages].concat(),
        );
        assert_column(
            &distribution[5],
            "value",
            &[[2.; WIDTH], [7.; WIDTH]].concat(),
        );
    }
}
