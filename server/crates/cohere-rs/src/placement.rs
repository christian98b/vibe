//! Word-boundary placement on the 10 ms grid.
//!
//! [`place_word_boundaries`] is a port of the reference processor's
//! `_place_word_boundaries` (plans/cohere-transcribe/ref/processing_cohere_asr_v2.py,
//! lines 47-110): a dynamic program that places the start and end of every
//! word near its CTC anchor. [`BoundaryScores`] prepares the head's two
//! classifier channels the way the reference's `_time_words` does, and
//! [`best_cut`] is the per-cut search the no-space cut decision still uses.

/// `0.5` on the word-start probability (the sigmoid of the class-0 logit) is
/// the point where a frame is more likely a word start than not.
pub(crate) const CUT_THRESHOLD: f32 = 0.5;

/// Log-sigmoid scores of the head's two channels, one entry per 10 ms
/// position. The last position is repeated once, so the final word can end
/// one past the last frame, as in the reference's `_time_words`.
pub(crate) struct BoundaryScores {
    /// Class 0: a word starts at the position.
    pub start: Vec<f64>,
    /// Class 1: a word ends at the position.
    pub end: Vec<f64>,
}

impl BoundaryScores {
    /// Reads the raw classifier logits of both channels as f64 log-sigmoid
    /// scores, with the last position repeated once. `None` when there is no
    /// head (empty channels).
    pub(crate) fn from_channels(start_logits: &[f32], end_logits: &[f32]) -> Option<Self> {
        if start_logits.is_empty() || end_logits.is_empty() {
            return None;
        }
        debug_assert_eq!(start_logits.len(), end_logits.len(), "one logit per channel and frame");
        let mut start: Vec<f64> = start_logits.iter().map(|&logit| logsigmoid(logit as f64)).collect();
        let mut end: Vec<f64> = end_logits.iter().map(|&logit| logsigmoid(logit as f64)).collect();
        start.push(*start.last()?);
        end.push(*end.last()?);
        Some(Self { start, end })
    }
}

/// `logsigmoid(x) = min(x, 0) - ln(1 + exp(-|x|))`, computed in f64 on the
/// host as the reference does.
fn logsigmoid(x: f64) -> f64 {
    x.min(0.0) - (1.0 + (-x.abs()).exp()).ln()
}

/// Port of the reference's `_place_word_boundaries`: places the start and end
/// of every word, `start_1 < end_1 <= start_2 < end_2 <= ...`, each word at
/// least `min_duration` frames long, each boundary within `window` frames of
/// its anchor, maximizing the sum of the boundary scores minus `penalty` per
/// frame of deviation from the anchor. Returns the frame indices per word, or
/// `None` when no placement satisfies the constraints.
pub(crate) fn place_word_boundaries(
    start_scores: &[f64],
    end_scores: &[f64],
    anchors: &[(i64, i64)],
    window: i64,
    penalty: f64,
    min_duration: i64,
) -> Option<Vec<(i64, i64)>> {
    if anchors.is_empty() {
        return Some(Vec::new());
    }
    const UNREACHABLE: f64 = -1e18;
    let num_positions = start_scores.len() as i64;
    let mut previous_start = 0i64;
    let mut previous_values: Vec<f64> = Vec::new();
    let mut previous_best: Vec<f64> = Vec::new();
    let mut previous_best_index: Vec<usize> = Vec::new();
    // One entry per boundary after the first: the previous window's start
    // and, per position of this window, the best previous position in it.
    let mut backpointers: Vec<(i64, Vec<usize>)> = Vec::new();

    for boundary in 0..2 * anchors.len() {
        let anchor = if boundary % 2 == 0 {
            anchors[boundary / 2].0
        } else {
            anchors[boundary / 2].1
        };
        let low = (anchor - window).max(0);
        let high = (anchor + window).min(num_positions - 1);
        if low > high {
            return None;
        }
        let channel = if boundary % 2 == 0 { start_scores } else { end_scores };
        let scores: Vec<f64> = (low..=high)
            .map(|position| channel[position as usize] - penalty * (position - anchor).abs() as f64)
            .collect();
        let values: Vec<f64>;
        if boundary == 0 {
            values = scores;
        } else {
            // An end comes at least `min_duration` frames after its start, a
            // start no earlier than the previous end.
            let gap = if boundary % 2 == 1 { min_duration } else { 0 };
            let previous_high = previous_start + previous_values.len() as i64 - 1;
            let mut back = Vec::with_capacity(scores.len());
            let mut current = Vec::with_capacity(scores.len());
            for (position, &score) in (low..=high).zip(scores.iter()) {
                let latest = (position - gap).min(previous_high) - previous_start;
                if latest < 0 {
                    back.push(0);
                    current.push(UNREACHABLE);
                    continue;
                }
                let latest = latest as usize;
                let best = previous_best[latest];
                back.push(previous_best_index[latest]);
                current.push(if best > UNREACHABLE / 2.0 { score + best } else { UNREACHABLE });
            }
            backpointers.push((previous_start, back));
            values = current;
        }
        if values.iter().copied().fold(f64::NEG_INFINITY, f64::max) < UNREACHABLE / 2.0 {
            return None;
        }
        // Running maxima; among equal maxima the latest position, as the
        // reference's maximum.accumulate does.
        previous_best.clear();
        previous_best_index.clear();
        let mut best = f64::NEG_INFINITY;
        let mut best_index = 0usize;
        for (index, &value) in values.iter().enumerate() {
            if value >= best {
                best = value;
                best_index = index;
            }
            previous_best.push(best);
            previous_best_index.push(best_index);
        }
        previous_start = low;
        previous_values = values;
    }

    // The last boundary takes the first maximum (numpy's argmax); the
    // backpointers took the latest best, as the reference does.
    let mut position = previous_start + first_argmax(&previous_values) as i64;
    let mut path = vec![position];
    let mut window_start = previous_start;
    for (start, index) in backpointers.iter().rev() {
        position = start + index[(position - window_start) as usize] as i64;
        window_start = *start;
        path.push(position);
    }
    path.reverse();
    Some((0..anchors.len()).map(|word| (path[2 * word], path[2 * word + 1])).collect())
}

/// The first index of the maximum, as `np.argmax` returns it.
fn first_argmax(values: &[f64]) -> usize {
    let mut best = 0usize;
    for index in 1..values.len() {
        if values[index] > values[best] {
            best = index;
        }
    }
    best
}

/// Best cut for a coarse cut at `coarse`, scored as
/// `boundary[t] - penalty * |t - coarse|`, so the head only moves a boundary when
/// its evidence outweighs the distance to the CTC estimate. Ties keep the cut
/// closest to `coarse`, then the earlier one. `window` is the full search width in
/// 10 ms frames, `[lo, hi]` the range the cut may take.
pub(crate) fn best_cut(boundary: &[f32], coarse: usize, window: usize, penalty: f32, lo: usize, hi: usize) -> (usize, f32) {
    if boundary.is_empty() {
        return (coarse, f32::NEG_INFINITY);
    }
    let half = window / 2;
    let low = lo.max(coarse.saturating_sub(half));
    let high = hi.min(coarse.saturating_add(half)).min(boundary.len() - 1);
    if low > high {
        return (coarse, f32::NEG_INFINITY);
    }
    let mut best = (coarse.clamp(low, high), f32::NEG_INFINITY);
    let mut best_deviation = i64::MAX;
    for frame in low..=high {
        let deviation = (frame as i64 - coarse as i64).abs();
        let value = if boundary[frame].is_finite() { boundary[frame] } else { 0.0 };
        let score = value - penalty * deviation as f32;
        if score > best.1 || (score == best.1 && deviation < best_deviation) {
            best = (frame, score);
            best_deviation = deviation;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Flat scores over `positions` positions: every boundary scores the same,
    /// so only the penalty separates placements.
    fn flat(positions: usize) -> Vec<f64> {
        vec![-0.5; positions]
    }

    #[test]
    fn window_clamps_at_the_array_edges() {
        // Ten positions; a window of 48 reaches past both ends, so every
        // window clamps to [0, 9] and the anchors themselves are placed.
        let scores = flat(10);
        assert_eq!(
            place_word_boundaries(&scores, &scores, &[(0, 9)], 48, 0.05, 4),
            Some(vec![(0, 9)])
        );
        assert_eq!(
            place_word_boundaries(&scores, &scores, &[(2, 7)], 48, 0.05, 4),
            Some(vec![(2, 7)])
        );
        // An anchor whose whole window lies outside the array is infeasible.
        assert_eq!(place_word_boundaries(&scores, &scores, &[(-100, -90)], 48, 0.05, 4), None);
    }

    #[test]
    fn min_duration_is_enforced() {
        // The end channel peaks at the anchor 12, but the word must last at
        // least 6 frames, so the end moves to 16 = start 10 + 6.
        let mut start_scores = vec![-5.0; 30];
        start_scores[10] = 0.0;
        let mut end_scores = vec![-3.0; 30];
        end_scores[12] = 0.0;
        let placed = place_word_boundaries(&start_scores, &end_scores, &[(10, 12)], 5, 0.05, 6).unwrap();
        assert_eq!(placed, vec![(10, 16)]);
        assert!(placed[0].1 - placed[0].0 >= 6);
    }

    #[test]
    fn penalty_prefers_the_anchor() {
        // A start peak four frames off the anchor gains 1.0 of score: with a
        // penalty of 0.05 per frame (cost 0.2) the boundary moves to the peak,
        // with a penalty of 1.0 (cost 4.0) it stays at the anchor.
        let mut start_scores = vec![-2.0; 60];
        start_scores[24] = -1.0;
        let end_scores = vec![-2.0; 60];
        let anchors = [(20, 30)];
        let moved = place_word_boundaries(&start_scores, &end_scores, &anchors, 48, 0.05, 6).unwrap();
        assert_eq!(moved, vec![(24, 30)]);
        let kept = place_word_boundaries(&start_scores, &end_scores, &anchors, 48, 1.0, 6).unwrap();
        assert_eq!(kept, vec![(20, 30)]);
    }

    #[test]
    fn placement_is_monotone_and_non_overlapping() {
        // Three words over sixty positions with varying scores: every word
        // keeps its minimum duration, starts no earlier than the previous
        // end, and stays inside its window.
        let start_scores: Vec<f64> = (0..60).map(|i| ((i * 7) % 13) as f64 - 6.0).collect();
        let end_scores: Vec<f64> = (0..60).map(|i| ((i * 5) % 11) as f64 - 5.0).collect();
        let anchors = [(5, 15), (20, 30), (35, 50)];
        let placed = place_word_boundaries(&start_scores, &end_scores, &anchors, 48, 0.05, 6).unwrap();
        assert_eq!(placed.len(), 3);
        for (word, &(anchor_start, anchor_end)) in placed.iter().zip(anchors.iter()) {
            let (start, end) = *word;
            assert!(end - start >= 6, "word {word:?} keeps the minimum duration");
            assert!((start - anchor_start).abs() <= 48, "start {start} inside its window");
            assert!((end - anchor_end).abs() <= 48, "end {end} inside its window");
        }
        for pair in placed.windows(2) {
            assert!(pair[0].0 < pair[0].1, "positive duration: {placed:?}");
            assert!(pair[0].1 <= pair[1].0, "non-overlapping: {placed:?}");
        }
    }

    #[test]
    fn infeasible_placement_returns_none() {
        let scores = flat(20);
        // Word one must end by frame 5 (anchor 3, window 2) but last six
        // frames from a start in frames 0..=2: no placement exists.
        assert_eq!(place_word_boundaries(&scores, &scores, &[(0, 3), (3, 6)], 2, 0.05, 6), None);
        // No anchors at all is trivially feasible.
        assert_eq!(place_word_boundaries(&scores, &scores, &[], 2, 0.05, 6), Some(vec![]));
    }

    #[test]
    fn the_repeated_last_position_ends_the_final_word_past_the_last_frame() {
        // Ten frames of zero logits read as scores with the last position
        // repeated once: eleven positions, the last two equal.
        let logits = vec![0.0f32; 10];
        let scores = BoundaryScores::from_channels(&logits, &logits).unwrap();
        assert_eq!(scores.start.len(), 11);
        assert_eq!(scores.start[10], scores.start[9]);
        // A word whose CTC end is one past the last frame (10) keeps it only
        // because position 10 exists; without the repeat the end clamps to
        // the last frame.
        let placed = place_word_boundaries(&scores.start, &scores.end, &[(2, 10)], 48, 0.05, 6).unwrap();
        assert_eq!(placed, vec![(2, 10)]);
        let short = place_word_boundaries(&scores.start[..10], &scores.end[..10], &[(2, 10)], 48, 0.05, 6).unwrap();
        assert_eq!(short, vec![(2, 9)]);
    }

    #[test]
    fn channels_are_read_as_start_then_end() {
        // Class 0 is the word-start logit, class 1 the word-end logit, and
        // each score is the f64 log-sigmoid of its logit.
        let scores = BoundaryScores::from_channels(&[3.0, 3.0], &[-1.0, -1.0]).unwrap();
        assert_eq!(scores.start.len(), 3, "two frames plus the repeated last position");
        assert!((scores.start[0] - logsigmoid(3.0)).abs() < 1e-12);
        assert!((scores.end[0] - logsigmoid(-1.0)).abs() < 1e-12);
        assert!(scores.start[0] > scores.end[0], "a positive logit scores higher");
        assert!(BoundaryScores::from_channels(&[], &[]).is_none(), "no head, no scores");
    }

    #[test]
    fn hand_computed_boundary_beats_the_coarse_cut() {
        // Coarse cut at 40 (4.0 s). Every value is an exact binary fraction, so
        // the scores are hand-computable and the tie is a real tie:
        //   boundary[40] = 0.5, boundary[44] = 1.0, deviation 4 frames.
        //   penalty 0.0625 -> 1.0 - 4 * 0.0625 = 0.75 > 0.5, the cut moves to 44.
        //   penalty 0.125  -> 1.0 - 4 * 0.125  = 0.50 == 0.50, the nearer cut wins.
        let mut boundary = vec![0.0f32; 100];
        boundary[40] = 0.5;
        boundary[44] = 1.0;
        let (cut, score) = best_cut(&boundary, 40, 48, 0.0625, 0, 99);
        assert_eq!(cut, 44);
        assert_eq!(score, 0.75, "1.0 - 4 * 0.0625");
        assert_eq!(
            best_cut(&boundary, 40, 48, 0.125, 0, 99).0,
            40,
            "the tie keeps the coarse cut"
        );
        assert_eq!(
            best_cut(&boundary, 40, 48, 0.0, 0, 99).0,
            44,
            "without a penalty the peak wins"
        );
        // A peak outside the half window (±24 frames) is not considered.
        boundary[44] = 0.0;
        boundary[70] = 0.9;
        assert_eq!(best_cut(&boundary, 40, 48, 0.0625, 0, 99).0, 40);
        // An empty head leaves the coarse cut alone.
        assert_eq!(best_cut(&[], 40, 48, 0.0625, 0, 99), (40, f32::NEG_INFINITY));
    }
}
