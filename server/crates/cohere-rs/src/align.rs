//! CTC word alignment; the word-boundary head's graph builder lives in
//! [`crate::boundary`].
//!
//! One chunk goes through two timestamp heads:
//!
//! ```text
//! decoder token ids ── ctc.token_to_label ──→ one CTC label per token
//!   ctc logits (classes × frames, 80 ms)
//!          Viterbi forced through the labels → one span per label, 80 ms grid
//! word-boundary head (ts.boundary.*, 10 ms grid): 128 × frames of mel + the tap
//!          → word-start and word-end logits per frame
//!   a dynamic program places every start and end within ts.window_frames of
//!   its CTC anchor, scoring the log-sigmoid channels minus ts.penalty per
//!   frame of deviation, at least ts.min_duration_frames per word
//! → Vec<Word>, start/end in centiseconds
//! ```
//! One 10 ms subframe is one centisecond, so subframe indices are the times a
//! [`Word`] carries; an encoder frame is `subsampling_factor` subframes. Both heads
//! emit up to seven subframes past the last spectrogram frame, so every word time
//! is capped at the region's spectrogram frame count, as the reference caps at the
//! audio's frames. Word cuts come from the metaspace marker `▁` where the tokenizer
//! emits one; inside a run without a marker the head decides only for a language
//! without word spacing — the only way to split ja and zh. For space-separated
//! languages the head refines the cuts between words, it never creates them.

use crate::model::{Model, TimestampConfig, Word};
use crate::placement::{best_cut, place_word_boundaries, BoundaryScores, CUT_THRESHOLD};
use crate::tokenizer::{Tokenizer, SPACE_MARKER};
use crate::{sys, Error, Result};

pub(crate) use crate::boundary::{build_boundary, BoundaryWeights};

/// One decoder token with its span on the 10 ms grid, `[start, end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TokenSpan {
    pub token: u32,
    pub start: usize,
    pub end: usize,
}

/// CTC label of a BPE token: `ctc.token_to_label` stores `-1` for "not an
/// output" and `-2` for the blank.
fn label_of(token: u32, ts: &TimestampConfig) -> Option<u32> {
    let raw = *ts.ctc_token_to_label.get(token as usize)?;
    (raw >= 0).then_some(raw as u32)
}

/// Viterbi forced alignment of the known `labels` against the per-frame `logits`:
/// the max-sum path through the extended sequence `[blank, L0, blank, L1, …,
/// L(n-1), blank]` of `2n + 1` states that emits every label in order. Per frame
/// a state may stay, advance by one, or advance by two over a blank — the last
/// only between two different labels, which forces a blank between repeated
/// labels. Mirrors the reference's `forced_align` + `merge_tokens`; returns one
/// `(start, end)` span per label on the 10 ms grid (`factor` subframes per encoder
/// frame). Too few frames: each is used twice (`split = 2`, the reference's
/// `repeat_interleave`) before giving up; `None` means no path exists.
fn forced_spans(
    logits: &[f32],
    frames: usize,
    classes: usize,
    blank: u32,
    labels: &[u32],
    factor: usize,
) -> Option<Vec<(usize, usize)>> {
    let n = labels.len();
    if n == 0 || frames == 0 || classes == 0 || blank as usize >= classes || labels.iter().any(|&label| label as usize >= classes)
    {
        return None;
    }
    // One frame per label, plus one between repeated labels; for faster speech
    // each frame is split in two, as in the reference.
    let repeats = labels.windows(2).filter(|pair| pair[0] == pair[1]).count();
    let needed = n + repeats;
    let split = if frames >= needed {
        1
    } else if frames * 2 >= needed {
        2
    } else {
        return None;
    };
    let steps = frames * split;
    let states = 2 * n + 1;
    let class_of = |state: usize| if state % 2 == 0 { blank } else { labels[state / 2] };
    let logit = |step: usize, class: u32| logits[(step / split) * classes + class as usize];

    // Forward pass. `back[t * states + s]` records how state `s` was reached at
    // frame `t`: 0 = stayed, 1 = from `s - 1`, 2 = from `s - 2`, 0xFF = unreachable.
    let mut back = vec![0xFFu8; steps * states];
    let mut previous = vec![f32::NEG_INFINITY; states];
    let mut current = vec![f32::NEG_INFINITY; states];
    previous[0] = logit(0, blank);
    previous[1] = logit(0, labels[0]);
    for t in 1..steps {
        for s in 0..states {
            let mut best = previous[s];
            let mut delta = 0u8;
            if s >= 1 && previous[s - 1] > best {
                best = previous[s - 1];
                delta = 1;
            }
            if s >= 2 && s % 2 == 1 && labels[s / 2] != labels[s / 2 - 1] && previous[s - 2] > best {
                best = previous[s - 2];
                delta = 2;
            }
            if best == f32::NEG_INFINITY {
                continue;
            }
            current[s] = best + logit(t, class_of(s));
            back[t * states + s] = delta;
        }
        std::mem::swap(&mut previous, &mut current);
        current.fill(f32::NEG_INFINITY);
    }
    // The path must end at the last label or the trailing blank.
    let last = if previous[states - 1] >= previous[states - 2] {
        states - 1
    } else {
        states - 2
    };
    if previous[last] == f32::NEG_INFINITY {
        return None;
    }
    // Backtrack, then merge the frames of each state into one span; blank
    // states are dropped, so the spans come out in label order.
    let mut path = vec![0usize; steps];
    let mut state = last;
    path[steps - 1] = state;
    for t in (1..steps).rev() {
        state -= back[t * states + state] as usize;
        path[t - 1] = state;
    }
    let mut spans = Vec::with_capacity(n);
    let mut t = 0;
    while t < steps {
        let state = path[t];
        if state % 2 == 0 {
            t += 1;
            continue;
        }
        let start = t;
        while t < steps && path[t] == state {
            t += 1;
        }
        spans.push((start * factor / split, t * factor / split));
    }
    debug_assert_eq!(spans.len(), n, "a forced path visits every label state once");
    Some(spans)
}

/// Times for the decoded tokens, from a Viterbi forced alignment of their CTC
/// labels against the logits.
///
/// `logits` is `classes` values per frame, frame-major — the layout of the
/// `(classes, frames)` tensor the CTC head is read back as. Every token with a
/// label gets its label's span; a token without one (label -1, or the blank)
/// gets a zero-length span at the end of the previous token, so the order of
/// the words is never disturbed by a CTC miss.
pub(crate) fn token_spans(tokens: &[u32], logits: &[f32], frames: usize, ts: &TimestampConfig) -> Vec<TokenSpan> {
    let factor = ts.subsampling_factor.max(1);
    let classes = ts.ctc_classes;
    let usable = if classes == 0 { 0 } else { frames.min(logits.len() / classes) };
    let labels: Vec<Option<u32>> = tokens.iter().map(|&token| label_of(token, ts)).collect();
    let wanted: Vec<u32> = labels.iter().flatten().copied().collect();
    let spans = forced_spans(logits, usable, classes, ts.ctc_blank_id, &wanted, factor);
    let mut result = Vec::with_capacity(tokens.len());
    let mut next = 0usize;
    let mut previous_end = 0usize;
    for (&token, &label) in tokens.iter().zip(&labels) {
        let assigned = label.and_then(|_| {
            let &(start, end) = spans.as_ref()?.get(next)?;
            next += 1;
            Some((start, end))
        });
        let (start, end) = assigned.unwrap_or((previous_end, previous_end));
        previous_end = end;
        result.push(TokenSpan { token, start, end });
    }
    result
}

/// Builds the words of one chunk: token spans on the 80 ms grid, word
/// boundaries placed on the 10 ms grid of the boundary head, text decoded per word.
///
/// `start_logits` / `end_logits` hold the head's raw class-0 (word-start) and
/// class-1 (word-end) logits per 10 ms frame; empty vectors mean "no head" and
/// the coarse CTC grid is used unchanged. `no_space` marks a language without
/// word spacing (ja, zh): only then may the head cut inside a token run.
///
/// `mel_frames` is the region's spectrogram frame count. The head emits one logit
/// per encoder subframe — up to seven past the last spectrogram frame — and the
/// CTC spans reach the same grid; as the reference scores and times only the
/// spectrogram frames (logits [:length], min(end, sum(lengths))), both channels
/// are truncated to `mel_frames` here and every word time is capped at it.
fn assemble(
    tokenizer: &Tokenizer,
    spans: &[TokenSpan],
    start_logits: &[f32],
    end_logits: &[f32],
    ts: &TimestampConfig,
    no_space: bool,
    mel_frames: usize,
) -> Vec<Word> {
    if spans.is_empty() {
        return Vec::new();
    }
    let start_logits = &start_logits[..start_logits.len().min(mel_frames)];
    let end_logits = &end_logits[..end_logits.len().min(mel_frames)];
    let min_duration = ts.boundary_min_duration_frames.max(1);
    let window = ts.boundary_window_frames.max(2);
    let penalty = ts.boundary_penalty.max(0.0);
    let starts_word = |token: u32| tokenizer.piece(token).is_some_and(|piece| piece.starts_with(SPACE_MARKER));

    // The word-start channel as a per-frame probability, for the no_space cut
    // decision in step 1; step 3 uses both channels as log-sigmoid scores.
    let start_probability: Vec<f32> = if no_space {
        start_logits.iter().map(|&logit| 1.0 / (1.0 + (-logit).exp())).collect()
    } else {
        Vec::new()
    };

    // 1. Token indices a word starts at. A metaspace marker always starts one; inside
    //    a run without markers only a language without word spacing lets the head
    //    decide (ja, zh) — for space-separated languages the head refines the cuts
    //    between words (step 3), never creates them.
    let mut cuts = vec![0usize];
    for index in 1..spans.len() {
        if starts_word(spans[index].token) {
            cuts.push(index);
            continue;
        }
        if !no_space {
            continue;
        }
        let lo = spans[index - 1].start + min_duration;
        let hi = spans[index].end.saturating_sub(min_duration);
        let (_, score) = best_cut(&start_probability, spans[index].start, window, penalty, lo, hi);
        if score >= CUT_THRESHOLD {
            cuts.push(index);
        }
    }

    // 2. One word per cut range, with the coarse span of its tokens, capped at
    //    the spectrogram frames: a span that ran past the audio ends there.
    let mut words = Vec::with_capacity(cuts.len());
    for (position, &start) in cuts.iter().enumerate() {
        let end = cuts.get(position + 1).copied().unwrap_or(spans.len());
        if end <= start {
            continue;
        }
        let ids: Vec<u32> = spans[start..end].iter().map(|span| span.token).collect();
        words.push(Word {
            start: spans[start].start.min(mel_frames) as i64,
            end: spans[end - 1].end.min(mel_frames) as i64,
            text: tokenizer.decode(&ids).trim_start_matches(' ').to_owned(),
        });
    }

    // 3. Place every word's start and end with the reference's dynamic program:
    //    each boundary within `window` frames of its CTC anchor, scored by the
    //    head's log-sigmoid channels minus `penalty` per frame of deviation, every
    //    word at least `min_duration` frames long; a word may start after the
    //    previous one ended — a pause stays a gap. With no head, or when no
    //    placement is feasible, the words keep their CTC times, as the reference
    //    does; there is no repair pass.
    if let Some(scores) = BoundaryScores::from_channels(start_logits, end_logits) {
        // The anchors are capped at the spectrogram frames too, so a coarse span
        // that ran past the audio cannot make the placement infeasible.
        let cap = mel_frames as i64;
        let anchors: Vec<(i64, i64)> = words.iter().map(|word| (word.start.min(cap), word.end.min(cap))).collect();
        let placed = place_word_boundaries(
            &scores.start,
            &scores.end,
            &anchors,
            window as i64,
            penalty as f64,
            min_duration as i64,
        );
        match placed {
            Some(placed) => {
                for (word, &(start, end)) in words.iter_mut().zip(placed.iter()) {
                    word.start = start.min(cap);
                    word.end = end.min(cap);
                }
            }
            None => tracing::warn!("infeasible word boundary placement; keeping the CTC word times"),
        }
    }
    words
}

/// Times and words for one chunk, from the two heads read back to the host:
/// `ctc_logits` with `classes` values per frame, `start_logits` / `end_logits`
/// with the boundary head's raw class-0 (word-start) and class-1 (word-end)
/// logits per 10 ms frame (empty when the head was not run). `no_space` is the
/// language's word spacing: without it (ja, zh) the boundary head may also cut
/// inside a token run. `ctc_frames` is the encoder frame count behind the CTC
/// logits and `mel_frames` the region's spectrogram frame count — the cap for
/// every word start and end, as the reference caps at the audio's frames.
pub(crate) fn words(
    model: &Model,
    ids: &[u32],
    ctc_logits: &[f32],
    ctc_frames: usize,
    mel_frames: usize,
    start_logits: &[f32],
    end_logits: &[f32],
    no_space: bool,
) -> Vec<Word> {
    let ts = &model.info.timestamp;
    let spans = token_spans(ids, ctc_logits, ctc_frames, ts);
    assemble(&model.tokenizer, &spans, start_logits, end_logits, ts, no_space, mel_frames)
}

// ------------------------------------------- language script guess ----------

/// Whether `codepoint` is a Chinese character or a Japanese kana, as the
/// reference's `_is_chinese_or_japanese_char`: the CJK ideograph blocks with their
/// extensions and compatibility ideographs, hiragana and katakana with the
/// phonetic extensions, and halfwidth katakana.
fn is_chinese_or_japanese_char(codepoint: u32) -> bool {
    const RANGES: &[(u32, u32)] = &[
        (0x4E00, 0x9FFF),
        (0x3400, 0x4DBF),
        (0x20000, 0x2A6DF),
        (0x2A700, 0x2B73F),
        (0x2B740, 0x2B81F),
        (0x2B820, 0x2CEAF),
        (0xF900, 0xFAFF),
        (0x2F800, 0x2FA1F),
        (0x3040, 0x30FF),
        (0x31F0, 0x31FF),
        (0xFF66, 0xFF9F),
    ];
    RANGES.iter().any(|&(low, high)| low <= codepoint && codepoint <= high)
}

/// Port of the reference's `_is_chinese_or_japanese_script`: whether most letters
/// of `text` are Chinese characters or kana (`2 * cjk > letters`) — a naive guess
/// of Chinese and Japanese, written without spaces, for `auto`, under which the
/// model does not report the language it detected. Letters are `char::is_alphabetic()`,
/// std's approximation of the reference's Unicode category `L*` (it also admits Nl
/// and Other_Alphabetic marks, which `category().startswith("L")` excludes; none
/// fall in the ranges above, so only the letter count can differ).
pub(crate) fn is_chinese_or_japanese_script(text: &str) -> bool {
    let mut letters = 0usize;
    let mut cjk = 0usize;
    for character in text.chars().filter(|character| character.is_alphabetic()) {
        letters += 1;
        cjk += is_chinese_or_japanese_char(character as u32) as usize;
    }
    2 * cjk > letters
}

// ------------------------------------------------- CTC head and helpers ----

pub(crate) type Tensor = *mut sys::ggml_tensor;
pub(crate) type Context = *mut sys::ggml_context;

/// `ts.ctc.*`: the head that produces the 80 ms alignment.
pub(crate) struct CtcWeights {
    weight: Tensor,
    bias: Tensor,
}

impl CtcWeights {
    pub(crate) fn resolve(mut tensor: impl FnMut(&str) -> Result<Tensor>) -> Result<Self> {
        Ok(Self {
            weight: tensor("ts.ctc.weight")?,
            bias: tensor("ts.ctc.bias")?,
        })
    }
}

/// Builds the CTC head over an encoder tap: `(classes, frames)` of logits. The head
/// stays f32 in every preset, because the logits reach tens of thousands.
pub(crate) unsafe fn build_ctc(ctx: Context, weights: &CtcWeights, encoder_tap: Tensor, ts: &TimestampConfig) -> Result<Tensor> {
    let classes = ts.ctc_classes as i64;
    let projection = matrix(ctx, weights.weight, "ts.ctc.weight", (*encoder_tap).ne[0], classes)?;
    let logits = sys::ggml_mul_mat(ctx, projection, encoder_tap);
    Ok(add_row_bias(ctx, logits, weights.bias, classes))
}

/// Reshapes a weight to the matrix `ggml_mul_mat` expects, `(in, out)`. The shape
/// is checked rather than trusted, so a differently packed conversion fails with the
/// tensor name instead of producing garbage timings. Shared with [`crate::boundary`].
pub(crate) unsafe fn matrix(ctx: Context, weight: Tensor, name: &str, input: i64, output: i64) -> Result<Tensor> {
    let elements = (*weight).ne[0] * (*weight).ne[1] * (*weight).ne[2] * (*weight).ne[3];
    if elements != input * output {
        return Err(Error::UnsupportedTensor {
            name: name.to_owned(),
            message: format!("{elements} elements, expected {input}×{output}"),
        });
    }
    Ok(sys::ggml_reshape_2d(ctx, weight, input, output))
}

/// Adds a bias along the first axis of a `(rows, *)` tensor. Shared with
/// [`crate::boundary`].
pub(crate) unsafe fn add_row_bias(ctx: Context, x: Tensor, bias: Tensor, rows: i64) -> Tensor {
    sys::ggml_add(ctx, x, sys::ggml_reshape_2d(ctx, bias, rows, 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A CTC path over `frames` frames: `labels[frame] == None` is the blank.
    fn logits_from(labels: &[Option<u32>], classes: usize) -> Vec<f32> {
        let mut logits = vec![0.0f32; labels.len() * classes];
        for (frame, label) in labels.iter().enumerate() {
            logits[frame * classes + label.unwrap_or((classes - 1) as u32) as usize] = 10.0;
        }
        logits
    }

    fn config() -> TimestampConfig {
        TimestampConfig {
            ctc_layer: 8,
            boundary_layer: 24,
            ctc_classes: 6,
            ctc_blank_id: 5,
            ctc_vocab: Vec::new(),
            ctc_token_to_label: vec![-1, 0, 1, 2, 3, 4, -2],
            boundary_hidden: 256,
            boundary_kernel: 5,
            boundary_dilations: vec![1, 2, 4, 8],
            boundary_mel_kernel: 5,
            boundary_group_norm_groups: 1,
            boundary_group_norm_eps: 1.0e-5,
            boundary_window_frames: 48,
            boundary_min_duration_frames: 6,
            boundary_penalty: 0.05,
            subsampling_factor: 8,
        }
    }

    fn tokenizer(pieces: &[&str]) -> Tokenizer {
        let mut tokens: Vec<String> = pieces.iter().map(|piece| piece.to_string()).collect();
        for byte in 0u8..=255 {
            tokens.push(format!("<0x{byte:02X}>"));
        }
        Tokenizer::from_arrays(tokens, &[], &[]).expect("vocabulary")
    }

    /// One token span, short enough to keep the test tables on one line.
    fn span(token: u32, start: usize, end: usize) -> TokenSpan {
        TokenSpan { token, start, end }
    }

    #[test]
    fn forced_path_recovers_the_known_spans() {
        // Three labels over ten frames, a blank around every emission: the forced
        // path is the drawn one, so the spans are exact.
        let ts = config();
        let tokens = [1u32, 2, 3]; // labels 0, 1, 2
        let path = [None, Some(0), Some(0), None, Some(1), Some(1), None, Some(2), Some(2), None];
        let spans = token_spans(&tokens, &logits_from(&path, 6), path.len(), &ts);
        assert_eq!(spans.len(), 3);
        assert_eq!((spans[0].start, spans[0].end), (8, 24));
        assert_eq!((spans[1].start, spans[1].end), (32, 48));
        assert_eq!((spans[2].start, spans[2].end), (56, 72));
    }

    #[test]
    fn repeated_labels_are_separated_by_a_blank() {
        // Both tokens carry label 1: CTC cannot emit a repeated label without a blank
        // between, so the forced path must spend a frame on the blank.
        let ts = config();
        let tokens = [2u32, 2];
        let path = [Some(1), None, Some(1), None];
        let spans = token_spans(&tokens, &logits_from(&path, 6), path.len(), &ts);
        assert_eq!((spans[0].start, spans[0].end), (0, 8));
        assert_eq!((spans[1].start, spans[1].end), (16, 24));
        assert!(spans[0].end < spans[1].start, "the blank frame keeps the spans apart");
    }

    #[test]
    fn too_few_frames_split_each_frame_in_two() {
        // Labels [1, 1] need three frames; with two the reference repeats each frame
        // (split = 2) instead of failing, and the blank still lands between the two
        // emissions. One frame is too few even split in two.
        let ts = config();
        let tokens = [2u32, 2];
        let path = [Some(1), None];
        let spans = token_spans(&tokens, &logits_from(&path, 6), path.len(), &ts);
        assert_eq!((spans[0].start, spans[0].end), (0, 8));
        assert_eq!((spans[1].start, spans[1].end), (12, 16));
        assert!(spans[0].end < spans[1].start);
        let spans = token_spans(&tokens, &logits_from(&path[..1], 6), 1, &ts);
        assert_eq!((spans[0].start, spans[0].end), (0, 0));
        assert_eq!((spans[1].start, spans[1].end), (0, 0));
    }

    #[test]
    fn forced_path_ignores_an_outlier_class_that_wins_every_argmax() {
        // Class 4 outscores everything on every frame, so the greedy argmax path
        // finds none of the tokens' labels (0, 1, 2); the forced path only visits
        // the blank and the wanted labels, so it recovers the true spans.
        let ts = config();
        let tokens = [1u32, 2, 3];
        let frames = 8;
        let mut logits = vec![0.0f32; frames * 6];
        for frame in 0..frames {
            logits[frame * 6 + 4] = 50.0;
        }
        for (frame, class) in [(0, 0), (1, 0), (2, 5), (3, 1), (4, 1), (5, 5), (6, 2), (7, 2)] {
            logits[frame * 6 + class] = 10.0;
        }
        for row in logits.chunks(6) {
            let best = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            assert_eq!(best, 4, "the outlier class wins every frame's argmax");
        }
        let spans = token_spans(&tokens, &logits, frames, &ts);
        assert_eq!((spans[0].start, spans[0].end), (0, 16));
        assert_eq!((spans[1].start, spans[1].end), (24, 40));
        assert_eq!((spans[2].start, spans[2].end), (48, 64));
    }

    #[test]
    fn token_spans_follow_the_ctc_path() {
        let ts = config();
        // Tokens 1..=4 carry labels 0..=3, token 6 is the blank.
        let tokens = [1u32, 2, 3, 4];
        let labels = [Some(0), Some(0), Some(1), Some(2), Some(2), Some(3), None, None];
        let spans = token_spans(&tokens, &logits_from(&labels, 6), labels.len(), &ts);
        assert_eq!(spans.len(), 4);
        assert_eq!((spans[0].start, spans[0].end), (0, 16));
        assert_eq!((spans[1].start, spans[1].end), (16, 24));
        assert_eq!((spans[2].start, spans[2].end), (24, 40));
        assert_eq!((spans[3].start, spans[3].end), (40, 48));
    }

    #[test]
    fn token_without_a_label_keeps_the_order() {
        let ts = config();
        // Token 0 has label -1, token 6 is the blank: neither may consume time.
        let tokens = [0u32, 1, 6, 2];
        let labels = [Some(0), Some(1)];
        let spans = token_spans(&tokens, &logits_from(&labels, 6), labels.len(), &ts);
        assert_eq!((spans[0].start, spans[0].end), (0, 0));
        assert_eq!((spans[1].start, spans[1].end), (0, 8));
        assert_eq!((spans[2].start, spans[2].end), (8, 8));
        assert_eq!((spans[3].start, spans[3].end), (8, 16));
    }

    #[test]
    fn words_from_synthetic_logits() {
        // "▁he" + "llo" form one word, "▁world" the next. Tokens 0..=2 carry CTC
        // labels 0..=2, a blank separates every pair: one encoder frame is eight
        // 10 ms subframes.
        let ts = TimestampConfig {
            ctc_classes: 4,
            ctc_blank_id: 3,
            ctc_token_to_label: vec![0, 1, 2, -2],
            ..config()
        };
        let tokenizer = tokenizer(&["▁he", "llo", "▁world"]);
        let tokens = [0u32, 1, 2];
        let path = [Some(0), Some(0), None, Some(1), Some(1), None, Some(2), Some(2)];
        let spans = token_spans(&tokens, &logits_from(&path, 4), path.len(), &ts);
        assert_eq!(spans, vec![span(0, 0, 16), span(1, 24, 40), span(2, 48, 64)]);

        // Flat zero logits: every position scores the same, so the penalty keeps
        // every boundary at its own CTC anchor — word two starts at 48, its first
        // token's start, not at the previous word's end.
        let flat = vec![0.0f32; 64];
        let assembled = assemble(&tokenizer, &spans, &flat, &flat, &ts, false, 64);
        assert_eq!(assembled.len(), 2);
        assert_eq!(assembled[0].text, "hello");
        assert_eq!(assembled[1].text, "world");
        assert_eq!((assembled[0].start, assembled[0].end), (0, 40));
        assert_eq!((assembled[1].start, assembled[1].end), (48, 64));

        // Both channels peak four frames behind the coarse cut (logit 20 against a
        // -20 background): the placement moves the word end and the next start to 44.
        let mut peaked_start = vec![-20.0f32; 64];
        let mut peaked_end = vec![-20.0f32; 64];
        peaked_start[44] = 20.0;
        peaked_end[44] = 20.0;
        let refined = assemble(&tokenizer, &spans, &peaked_start, &peaked_end, &ts, false, 64);
        assert_eq!((refined[0].start, refined[0].end), (0, 44));
        assert_eq!((refined[1].start, refined[1].end), (44, 64));
    }

    #[test]
    fn refinement_respects_the_minimum_duration() {
        let ts = TimestampConfig {
            boundary_min_duration_frames: 6,
            ..config()
        };
        let tokenizer = tokenizer(&["▁ab", "▁cd"]);
        let spans = vec![span(0, 0, 40), span(1, 40, 80)];
        // Both channels peak twelve frames before the coarse cut (logit 20 against
        // -20); the gain dwarfs the penalty (12 * 0.05 = 0.6), so the cut moves to
        // 28 and both words keep more than `min_duration_frames`.
        let mut start_logits = vec![-20.0f32; 120];
        let mut end_logits = vec![-20.0f32; 120];
        start_logits[28] = 20.0;
        end_logits[28] = 20.0;
        let refined = assemble(&tokenizer, &spans, &start_logits, &end_logits, &ts, false, 120);
        assert_eq!((refined[0].start, refined[0].end), (0, 28));
        assert_eq!((refined[1].start, refined[1].end), (28, 80));
        assert!(refined[0].end - refined[0].start >= ts.boundary_min_duration_frames as i64);
        assert!(refined[1].end - refined[1].start >= ts.boundary_min_duration_frames as i64);
    }

    #[test]
    fn a_degenerate_word_keeps_its_ctc_times_without_a_head() {
        let ts = config();
        let tokenizer = tokenizer(&["▁ab", "▁cd"]);
        // Two tokens whose CTC runs collapsed onto each other: the second span is
        // empty. Without the head the words keep the CTC times, as the reference
        // does — no repair pass.
        let spans = vec![span(0, 0, 20), span(1, 20, 20)];
        let kept = assemble(&tokenizer, &spans, &[], &[], &ts, false, 40);
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].end, 20);
        assert_eq!(kept[1].start, 20);
        assert_eq!(kept[1].end, 20);
        // With the head, the dynamic program itself gives the word its minimum
        // duration: flat scores keep every boundary at its anchor except the last
        // end, which must move to start + min_duration (26).
        let flat = vec![0.0f32; 40];
        let placed = assemble(&tokenizer, &spans, &flat, &flat, &ts, false, 40);
        assert_eq!((placed[0].start, placed[0].end), (0, 20));
        assert_eq!((placed[1].start, placed[1].end), (20, 26));
    }

    #[test]
    fn heads_split_cjk_text_without_metaspace_markers() {
        let ts = config();
        let tokenizer = tokenizer(&["▁", "你", "好", "世", "界"]);
        // Four tokens of eight frames each, no metaspace marker after the first:
        // only the head can cut here.
        let spans: Vec<TokenSpan> = (0..4).map(|index| span(1 + index as u32, index * 8, index * 8 + 8)).collect();
        // A strong word-start peak at frame 16 (class-0 logit 20 against -20).
        let mut start_logits = vec![-20.0f32; 40];
        let end_logits = vec![-20.0f32; 40];
        start_logits[16] = 20.0;
        let split = assemble(&tokenizer, &spans, &start_logits, &end_logits, &ts, true, 40);
        assert_eq!(split.len(), 2, "{split:?}");
        assert_eq!(split[0].text, "你好");
        assert_eq!(split[1].text, "世界");
        assert_eq!((split[0].start, split[0].end), (0, 16));
        assert_eq!((split[1].start, split[1].end), (16, 32));

        // Without the head the whole run stays one word.
        let unsplit = assemble(&tokenizer, &spans, &[], &[], &ts, true, 40);
        assert_eq!(unsplit.len(), 1);
        assert_eq!(unsplit[0].text, "你好世界");
    }

    #[test]
    fn head_peaks_split_only_languages_without_word_spacing() {
        let ts = config();
        // "▁St" + "adt" form one word, "▁ist" the next; a strong head peak sits at
        // the start of "adt", inside the first word.
        let tokenizer = tokenizer(&["▁St", "adt", "▁ist"]);
        let spans = vec![span(0, 0, 24), span(1, 24, 48), span(2, 48, 72)];
        let mut start_logits = vec![-20.0f32; 80];
        let end_logits = vec![-20.0f32; 80];
        start_logits[24] = 20.0;
        // Space-separated language: the peak inside the word must not split it. The
        // placement still moves the first word's start to the peak — the reference
        // places every boundary, the first start included.
        let spaced = assemble(&tokenizer, &spans, &start_logits, &end_logits, &ts, false, 80);
        assert_eq!(spaced.len(), 2, "{spaced:?}");
        assert_eq!(spaced[0].text, "Stadt");
        assert_eq!(spaced[1].text, "ist");
        assert_eq!((spaced[0].start, spaced[0].end), (24, 48));
        assert_eq!((spaced[1].start, spaced[1].end), (48, 72));
        // No word spacing (ja, zh): the head cuts at the peak, token by token.
        let unspaced = assemble(&tokenizer, &spans, &start_logits, &end_logits, &ts, true, 80);
        assert_eq!(unspaced.len(), 3, "{unspaced:?}");
        assert_eq!(unspaced[0].text, "St");
        assert_eq!(unspaced[1].text, "adt");
        assert_eq!(unspaced[2].text, "ist");
        assert_eq!((unspaced[0].start, unspaced[0].end), (0, 24));
        assert_eq!((unspaced[1].start, unspaced[1].end), (24, 48));
        assert_eq!((unspaced[2].start, unspaced[2].end), (48, 72));
    }

    #[test]
    fn a_peak_in_the_pause_moves_the_next_word_start() {
        // Two words with a pause between their CTC spans. The word-end channel peaks
        // at 44 and the word-start channel at 60, both inside the pause: the placement
        // ends the first word at 44 and starts the next at 60, where the old per-cut
        // search left the start at the previous end.
        let ts = config();
        let tokenizer = tokenizer(&["▁ab", "▁cd"]);
        let spans = vec![span(0, 10, 40), span(1, 40, 90)];
        let mut start_logits = vec![-20.0f32; 100];
        let mut end_logits = vec![-20.0f32; 100];
        for frame in [10, 60] {
            start_logits[frame] = 20.0;
        }
        for frame in [44, 90] {
            end_logits[frame] = 20.0;
        }
        let placed = assemble(&tokenizer, &spans, &start_logits, &end_logits, &ts, false, 100);
        assert_eq!((placed[0].start, placed[0].end), (10, 44));
        assert_eq!((placed[1].start, placed[1].end), (60, 90));
        assert!(placed[1].start > placed[0].end, "the pause stays a gap: {placed:?}");
    }

    #[test]
    fn word_times_are_capped_at_the_spectrogram_frames() {
        // The last label lands on the last encoder frame: eight encoder frames are
        // 64 subframes, but the region holds only 60 spectrogram frames, so the coarse
        // span ends four past the audio (review finding 1).
        let ts = config();
        let tokenizer = tokenizer(&["▁ab", "▁cd"]);
        let spans = vec![span(0, 0, 32), span(1, 32, 64)];
        let mel_frames = 60;
        // No head: the CTC fallback keeps the coarse times, capped at mel_frames.
        let words = assemble(&tokenizer, &spans, &[], &[], &ts, false, mel_frames);
        assert_eq!((words[0].start, words[0].end), (0, 32));
        assert_eq!((words[1].start, words[1].end), (32, 60));
        // The head's logits run to all 64 subframes and the end channel peaks at 63,
        // past mel_frames: truncated to the spectrogram frames, neither the anchors
        // nor the placement can push a word past 60.
        let mut start_logits = vec![-20.0f32; 64];
        let mut end_logits = vec![-20.0f32; 64];
        start_logits[32] = 20.0;
        end_logits[63] = 20.0;
        let placed = assemble(&tokenizer, &spans, &start_logits, &end_logits, &ts, false, mel_frames);
        assert!(placed.iter().all(|word| word.start <= 60 && word.end <= 60), "{placed:?}");
        assert_eq!((placed[0].start, placed[0].end), (0, 32), "{placed:?}");
        assert_eq!((placed[1].start, placed[1].end), (32, 60), "{placed:?}");
    }

    #[test]
    fn chinese_or_japanese_script_is_mostly_cjk_letters() {
        // Hiragana, katakana (with the prolonged sound mark and in halfwidth form)
        // and CJK ideographs all fall in the reference's ranges.
        assert!(is_chinese_or_japanese_script("あいうえお"));
        assert!(is_chinese_or_japanese_script("アイウエオ"));
        assert!(is_chinese_or_japanese_script("カタカナー"));
        assert!(is_chinese_or_japanese_script("ｱｲｳｴｵ"));
        assert!(is_chinese_or_japanese_script("你好世界"));
        // German text is letters, none of them CJK.
        assert!(!is_chinese_or_japanese_script("Hallo Welt"));
        assert!(!is_chinese_or_japanese_script("Grüße aus München"));
        // Mixed text follows the 2 * cjk > letters rule, not the presence of any CJK
        // character: two CJK letters among seven lose, four among seven win, and a
        // tie loses (the rule is strictly greater).
        assert!(!is_chinese_or_japanese_script("Hello 世界"));
        assert!(is_chinese_or_japanese_script("你好世界abc"));
        assert!(!is_chinese_or_japanese_script("ab你好"));
        assert!(is_chinese_or_japanese_script("a你好"));
        // Digits and punctuation are not letters; no letters means no script.
        assert!(!is_chinese_or_japanese_script("123 !?"));
        assert!(!is_chinese_or_japanese_script(""));
    }
}
