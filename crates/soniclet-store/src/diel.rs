//! Diel (24-hour circadian) acoustic activity aggregator (Dawn / Day / Dusk / Night).

use serde::{Deserialize, Serialize};

/// 24-hour diel activity summary across UTC hours `0..24`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DielSummary {
    /// Raw detection counts per UTC hour bin `[0..24)`.
    pub hourly_counts: [usize; 24],
    /// Normalized fraction of total detections per UTC hour bin (sums to 1.0 when non-empty).
    pub hourly_rates: [f64; 24],
    /// Dawn count (`05:00..07:00` UTC).
    pub dawn_count: usize,
    /// Day count (`07:00..17:00` UTC).
    pub day_count: usize,
    /// Dusk count (`17:00..19:00` UTC).
    pub dusk_count: usize,
    /// Night count (`19:00..24:00` and `00:00..05:00` UTC).
    pub night_count: usize,
}

/// Compute 24-hour diel activity counts, normalized hourly rates, and dawn/day/dusk/night totals
/// from a slice of event timestamps expressed in UTC hours (wrapped modulo 24.0).
pub fn compute_diel_activity(timestamps_utc_hours: &[f64]) -> DielSummary {
    let mut hourly_counts = [0usize; 24];
    let mut total = 0usize;

    for &h in timestamps_utc_hours {
        if !h.is_finite() {
            continue;
        }
        let wrapped = h.rem_euclid(24.0);
        let bin = (wrapped.floor() as usize).min(23);
        hourly_counts[bin] += 1;
        total += 1;
    }

    let mut hourly_rates = [0.0_f64; 24];
    if total > 0 {
        let inv = 1.0 / total as f64;
        for (i, &c) in hourly_counts.iter().enumerate() {
            hourly_rates[i] = c as f64 * inv;
        }
    }

    let dawn_count: usize = hourly_counts[5..7].iter().sum();
    let day_count: usize = hourly_counts[7..17].iter().sum();
    let dusk_count: usize = hourly_counts[17..19].iter().sum();
    let night_count: usize =
        hourly_counts[0..5].iter().sum::<usize>() + hourly_counts[19..24].iter().sum::<usize>();

    DielSummary {
        hourly_counts,
        hourly_rates,
        dawn_count,
        day_count,
        dusk_count,
        night_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diel_activity_bins_dawn_day_dusk_and_night_correctly() {
        // 2 dawn (5.5, 6.2), 3 day (8.0, 12.5, 16.9), 1 dusk (18.1), 4 night (20.0, 23.5, 1.0, 26.2->2.2)
        let hours = [5.5, 6.2, 8.0, 12.5, 16.9, 18.1, 20.0, 23.5, 1.0, 26.2];
        let d = compute_diel_activity(&hours);
        assert_eq!(d.dawn_count, 2);
        assert_eq!(d.day_count, 3);
        assert_eq!(d.dusk_count, 1);
        assert_eq!(d.night_count, 4);
        let rate_sum: f64 = d.hourly_rates.iter().sum();
        assert!((rate_sum - 1.0).abs() < 1e-12);
        assert_eq!(d.hourly_counts[2], 1); // 26.2 mod 24 = 2.2
    }
}
