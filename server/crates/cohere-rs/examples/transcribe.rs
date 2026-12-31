//! Transcribes one WAV file with a `cohere_v2` GGUF.
//!
//! Usage: `transcribe <model.gguf> <vad-model> <audio.wav> [language]`
//!
//! The audio must be 16 kHz mono PCM, as everywhere else in this workspace;
//! `server/fixtures/*.wav` is. Pass `auto` (or nothing) to let the model pick
//! the language token, which Cohere never reports back.

use cohere_rs::Model;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let model_path = args
        .next()
        .ok_or("usage: transcribe <model.gguf> <vad-model> <audio.wav> [language]")?;
    let vad_path = args.next().ok_or("missing VAD model")?;
    let audio_path = args.next().ok_or("missing audio file")?;
    let language = args.next().unwrap_or_else(|| "auto".to_string());

    let model = Model::load_with(model_path, true, -1)?;
    let info = model.info();
    eprintln!(
        "model: {} ({} languages, {} encoder layers, on_gpu={})",
        info.variant,
        info.languages.len(),
        info.encoder.n_layers,
        model.on_gpu()
    );
    let mut vad = vad_rs::Vad::new(vad_path, vad_rs::Options::regions())?;

    let mut reader = hound::WavReader::open(audio_path)?;
    if reader.spec().sample_rate != 16_000 || reader.spec().channels != 1 {
        return Err("audio must be 16 kHz mono".into());
    }
    let samples = reader
        .samples::<i16>()
        .map(|sample| sample.map(|value| value as f32 / 32768.0))
        .collect::<Result<Vec<_>, _>>()?;
    eprintln!("audio: {:.2} s", samples.len() as f32 / 16_000.0);

    let started = std::time::Instant::now();
    let result = model.transcribe_with(
        &mut vad,
        &samples,
        &language,
        || false,
        |segment| eprintln!("segment: {:?}", segment.text),
        |progress| eprintln!("progress: {progress}%"),
    )?;
    let elapsed = started.elapsed().as_secs_f64();

    println!("segments={}", result.segments.len());
    for segment in &result.segments {
        println!("text={:?}", segment.text);
        for word in &segment.words {
            println!("  word {:>6} .. {:>6} cs  {:?}", word.start, word.end, word.text);
        }
    }
    let characters: usize = result.segments.iter().map(|segment| segment.text.chars().count()).sum();
    println!("elapsed={elapsed:.2}s chars={characters}");
    Ok(())
}
