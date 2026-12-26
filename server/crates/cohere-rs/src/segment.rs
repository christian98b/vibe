//! Shaping one region's words into the segment the engine reports: text, spans
//! moved onto the recording's timeline, and the split of a region that outgrows
//! the model's clip limit.

use crate::model::Word;

/// Joins the words of one region into its text. Languages that are written
/// without spaces between words are joined without one.
pub(crate) fn text_from_words<'a>(words: impl IntoIterator<Item = &'a Word>, no_space: bool) -> String {
    let mut text = String::new();
    for word in words {
        let piece = word.text.trim();
        if piece.is_empty() {
            continue;
        }
        if !text.is_empty() && !no_space {
            text.push(' ');
        }
        text.push_str(piece);
    }
    text
}

/// Gives every word the leading space the region's text separates it by, so
/// concatenating the word texts rebuilds that text. That is the shape the
/// server expects of every engine's words — whisper's keep theirs, and its
/// speaker attribution rebuilds a diarized run's text by joining its words.
/// A language without word spacing joins its words with nothing, so they
/// stay as they are.
pub(crate) fn with_leading_spaces(words: Vec<Word>, no_space: bool) -> Vec<Word> {
    if no_space {
        return words;
    }
    words
        .into_iter()
        .map(|word| Word {
            text: format!(" {}", word.text),
            ..word
        })
        .collect()
}

/// Moves a region's words onto the recording's timeline and drops the ones that
/// cannot be reported: an empty text, or a word that starts at or past the region
/// end. Words keep the order the head produced them in.
///
/// `offset_cs` is the region's start and `region_end_cs` its end on the recording's
/// timeline: no word is reported past the region end, even when a head placed a
/// boundary past the last frame — the mel grid holds one frame more than the region
/// has centiseconds.
pub(crate) fn place(words: Vec<Word>, offset_cs: i64, region_end_cs: i64) -> Vec<Word> {
    let mut placed = words
        .into_iter()
        .filter_map(|word| {
            let text = word.text.trim();
            if text.is_empty() {
                return None;
            }
            let start = word.start.max(0).saturating_add(offset_cs);
            if start >= region_end_cs {
                return None;
            }
            // The engine groups sentences out of spans, which needs every word
            // to cover at least one centisecond; the cap at the region end comes
            // first and cannot clip that minimum, the start being inside the region.
            let end = word.end.max(0).saturating_add(offset_cs).min(region_end_cs).max(start + 1);
            Some(Word {
                start,
                end,
                text: text.to_owned(),
            })
        })
        .collect::<Vec<_>>();
    placed.sort_by_key(|word| word.start);
    placed
}

/// Cuts a VAD region into pieces the model can take. The VAD chunker works in
/// milliseconds and knows nothing about the model's own clip limit, so a region
/// longer than `max_samples` is transcribed as several pieces, in order. Each
/// piece after the first starts `overlap` samples before the previous one ends,
/// so a word at a seam is transcribed whole by one of the two pieces.
pub(crate) fn split_region(range: vad_rs::SpeechSegment, max_samples: usize, overlap: usize) -> Vec<vad_rs::SpeechSegment> {
    let length = range.end_sample.saturating_sub(range.start_sample);
    if length == 0 {
        return Vec::new();
    }
    if max_samples <= 1 || length <= max_samples {
        return vec![range];
    }
    // An overlap that leaves a step of one sample or none would grind the region
    // sample by sample (or never advance); such a config is absurd — meta.rs
    // rejects it at load — so the region is cut without overlap instead.
    let overlap = if overlap >= max_samples.saturating_sub(1) {
        0
    } else {
        overlap
    };
    let step = max_samples - overlap;
    let mut pieces = Vec::new();
    let mut start = range.start_sample;
    loop {
        let end = (start + max_samples).min(range.end_sample);
        pieces.push(vad_rs::SpeechSegment {
            start_sample: start,
            end_sample: end,
        });
        if end >= range.end_sample {
            return pieces;
        }
        start += step;
    }
}

/// Drops the words a piece shares with the next one, so every word is emitted
/// exactly once. Consecutive pieces of one region overlap by `overlap_cs`
/// centiseconds; all but the last piece drop the words that end after
/// `end_cs - overlap_cs`, because the next piece re-transcribes that stretch
/// and reports those words whole, where this piece would cut them at its edge.
///
/// The drop is by word end on the earlier piece, not by word start on the later
/// one: that is what lets the piece seeing a seam word in full emit it. Dropping
/// from both sides would lose every word touching the overlap.
pub(crate) fn drop_seam_words(words: Vec<Word>, end_cs: i64, overlap_cs: i64, last: bool) -> Vec<Word> {
    if last || overlap_cs <= 0 {
        return words;
    }
    let cut = end_cs - overlap_cs;
    words.into_iter().filter(|word| word.end <= cut).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(start: i64, end: i64, text: &str) -> Word {
        Word {
            start,
            end,
            text: text.to_owned(),
        }
    }

    #[test]
    fn joins_words_with_a_space_unless_the_language_has_none() {
        let words = [word(0, 8, " hello"), word(8, 20, " world ")];
        assert_eq!(text_from_words(&words, false), "hello world");
        assert_eq!(text_from_words(&words, true), "helloworld");
        assert_eq!(text_from_words(&[], false), "");
    }

    #[test]
    fn leading_spaces_make_the_words_spell_the_text() {
        let words = vec![word(0, 8, "hello"), word(8, 20, "world")];
        let spaced = with_leading_spaces(words.clone(), false);
        assert_eq!(spaced[0].text, " hello");
        let joined = spaced.iter().map(|word| word.text.as_str()).collect::<String>();
        assert_eq!(joined.trim(), text_from_words(&words, false));
        // A language without word spacing keeps its words untouched, and they
        // already spell the text.
        let untouched = with_leading_spaces(words.clone(), true);
        assert_eq!(untouched, words);
        let joined = untouched.iter().map(|word| word.text.as_str()).collect::<String>();
        assert_eq!(joined, text_from_words(&words, true));
    }

    #[test]
    fn moves_words_onto_the_timeline_and_drops_empty_ones() {
        let words = vec![word(0, 8, ""), word(4, 4, "   "), word(8, 20, "welt"), word(0, 4, "hallo")];
        let placed = place(words, 1_200, 1_300);
        assert_eq!(placed, [word(1_200, 1_204, "hallo"), word(1_208, 1_220, "welt")]);
    }

    #[test]
    fn keeps_a_span_that_does_not_advance_at_one_centisecond() {
        let placed = place(vec![word(10, 10, "und")], 0, 100);
        assert_eq!(placed, [word(10, 11, "und")]);
    }

    #[test]
    fn caps_word_ends_at_the_region_end() {
        // A word the heads timed past the region's last frame is reported up to the
        // region end, never past it (review finding 1).
        let placed = place(vec![word(0, 150, "a"), word(90, 200, "b")], 0, 100);
        assert_eq!(placed, [word(0, 100, "a"), word(90, 100, "b")]);
        // The cap is on the recording's timeline: offset 1000, region end 1020.
        let placed = place(vec![word(0, 50, "a")], 1_000, 1_020);
        assert_eq!(placed, [word(1_000, 1_020, "a")]);
        // A word starting at or past the region end has no audio in this region.
        assert!(place(vec![word(100, 150, "a")], 0, 100).is_empty());
        assert!(place(vec![word(120, 150, "a")], 0, 100).is_empty());
    }

    #[test]
    fn splits_a_region_that_outgrows_the_clip_limit() {
        let range = vad_rs::SpeechSegment {
            start_sample: 1_000,
            end_sample: 9_000,
        };
        let pieces = split_region(range, 3_000, 0);
        assert_eq!(
            pieces,
            [
                vad_rs::SpeechSegment {
                    start_sample: 1_000,
                    end_sample: 4_000
                },
                vad_rs::SpeechSegment {
                    start_sample: 4_000,
                    end_sample: 7_000
                },
                vad_rs::SpeechSegment {
                    start_sample: 7_000,
                    end_sample: 9_000
                },
            ]
        );
        assert_eq!(split_region(range, 30_000, 0), [range]);
        assert!(split_region(
            vad_rs::SpeechSegment {
                start_sample: 5,
                end_sample: 5
            },
            3_000,
            0
        )
        .is_empty());
    }

    #[test]
    fn overlapping_pieces_step_by_the_window_minus_the_overlap() {
        let range = vad_rs::SpeechSegment {
            start_sample: 0,
            end_sample: 100,
        };
        // Window 40, overlap 10: each piece starts 30 after the previous one,
        // and the last piece ends at the region end instead of trailing off.
        assert_eq!(
            split_region(range, 40, 10),
            [
                vad_rs::SpeechSegment {
                    start_sample: 0,
                    end_sample: 40
                },
                vad_rs::SpeechSegment {
                    start_sample: 30,
                    end_sample: 70
                },
                vad_rs::SpeechSegment {
                    start_sample: 60,
                    end_sample: 100
                },
            ]
        );
        // An overlap at or above the window is rejected (next test): the region is
        // cut without overlap, never ground sample by sample.
        assert_eq!(split_region(range, 40, 100), split_region(range, 40, 0));
        // No overlap keeps the old touching pieces; a short region is one piece.
        assert_eq!(split_region(range, 40, 0).len(), 3);
        assert_eq!(split_region(range, 200, 10), [range]);
    }

    #[test]
    fn an_overlap_that_eats_the_window_is_rejected() {
        let range = vad_rs::SpeechSegment {
            start_sample: 0,
            end_sample: 100,
        };
        // An overlap at, above, or one below the window would leave a step of one
        // sample or none — an infinite or sample-wise loop (review finding 7). The
        // region is cut without overlap instead, so every piece advances by the window.
        for overlap in [39, 40, 100, usize::MAX] {
            assert_eq!(
                split_region(range, 40, overlap),
                split_region(range, 40, 0),
                "overlap {overlap}"
            );
        }
        assert_eq!(split_region(range, 40, 0).len(), 3);
        // A window of one sample or none is refused rather than ground sample by sample.
        assert_eq!(split_region(range, 1, 0), [range]);
        assert_eq!(split_region(range, 0, 0), [range]);
    }

    #[test]
    fn seam_words_are_emitted_once_by_the_piece_that_sees_them_whole() {
        let words = vec![word(0, 20, "a"), word(25, 35, "b"), word(40, 50, "c")];
        // A piece ending at 60 cs with a 30 cs overlap cuts at 30 cs: only the
        // word ending by then stays; the next piece reports the others whole.
        assert_eq!(drop_seam_words(words.clone(), 60, 30, false), [word(0, 20, "a")]);
        // The last piece keeps everything, and so does a piece without overlap.
        assert_eq!(drop_seam_words(words.clone(), 60, 30, true).len(), 3);
        assert_eq!(drop_seam_words(words.clone(), 60, 0, false).len(), 3);
    }
}
