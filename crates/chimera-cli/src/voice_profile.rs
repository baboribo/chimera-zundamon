//! Offline voice profiles drive the normal physical synthesizer and speech/song planners.

use std::collections::BTreeMap;
use std::io::Read;

use chimera::anatomy::human::{ArticKey, ArticPatch, BodyMix, HumanBody, NEUTRAL};
use chimera::control::score::{ControlKey, Gesture, Targets};
use chimera::phonetics::ipa::{skipped_ipa, tokenize_ipa};
use chimera::phonetics::korean::{Korean, is_hangul};
use chimera::phonetics::planner::{
    PlanOptions, is_vowel, offglide, onglide, plan_utterance, vowel_artic,
};
use chimera::phonetics::syllables::read_lyrics;
use chimera::phonetics::{Intonation, Segment, Syllable};
use chimera::util::optimize::{NelderMeadOpts, nelder_mead};
use chimera::voice::human_airway::HumanAirway;
use chimera::voice::human_voice::{HumanVoice, SourcePatch};
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::{Ctx, FS, peak, render, wav_name};

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct VoiceProfile {
    pub body: BodyMix,
    #[serde(skip_serializing_if = "Option::is_none")]
    tract_scale: Option<f64>,
    pub source: SourcePatch,
    speech_hz: f64,
    speech_rate: f64,
    speech_accent: f64,
    pub vibrato: f64,
    #[serde(default)]
    vowels: BTreeMap<String, ArticPatch>,
}

impl VoiceProfile {
    pub fn load(path: &str) -> Result<Self, String> {
        let profile: Self = read_json(path)?;
        let source = profile.source;
        for (field, value, lo, hi) in [
            ("speechHz", Some(profile.speech_hz), 70.0, 700.0),
            ("tractScale", profile.tract_scale, 0.82, 1.18),
            ("speechRate", Some(profile.speech_rate), 0.5, 3.0),
            ("speechAccent", Some(profile.speech_accent), 0.0, 0.6),
            ("vibrato", Some(profile.vibrato), 0.0, 100.0),
            ("source.pressure", source.pressure, 2.0, 15.0),
            ("source.glide", source.glide, 0.0, 0.3),
            ("source.drift", source.drift, 0.0, 50.0),
            ("source.vibratoDepth", source.vibrato_depth, 0.0, 100.0),
            ("source.vibratoRate", source.vibrato_rate, 0.0, 12.0),
            ("source.breathiness", source.breathiness, 0.0, 1.0),
            ("source.brightness", source.brightness, 0.0, 1.0),
            ("source.tension", source.tension, 0.0, 1.0),
            ("source.roughness", source.roughness, 0.0, 1.0),
            ("source.fry", source.fry, 0.0, 1.0),
        ] {
            if value.is_some_and(|x| !(lo..=hi).contains(&x)) {
                return Err(format!("{path}: {field} must be between {lo} and {hi}"));
            }
        }
        if source.f0.is_some() || source.voiced == Some(false) {
            return Err(format!(
                "{path}: pitch and voicing come from the speech or singing score"
            ));
        }
        Ok(profile)
    }

    pub fn anatomy(&self) -> HumanBody {
        let mut body = self.body.body();
        body.scale *= self.tract_scale.unwrap_or(1.0);
        body
    }

    /// Apply the measured vowel postures while retaining the planner's coarticulation and timing.
    pub fn apply_vowels(&self, gestures: &mut [Gesture]) {
        for gesture in gestures {
            if let Some(posture) = self.vowels.get(gesture.label_str()) {
                for (key, value) in posture.iter() {
                    if gesture.targets.has(key) {
                        gesture.targets.set(key, value);
                    }
                }
            }
        }
    }
}

fn read_json<T: DeserializeOwned>(path: &str) -> Result<T, String> {
    let mut text = String::new();
    if path == "-" {
        std::io::stdin()
            .read_to_string(&mut text)
            .map_err(|e| e.to_string())?;
    } else {
        text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    }
    serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))
}

fn checked_ipa(ipa: &str, allow: bool) -> Result<Vec<Segment>, String> {
    let report = skipped_ipa(ipa);
    if !report.is_empty() {
        let warnings = report.warnings().join("; ");
        if !allow {
            return Err(format!(
                "Chimera cannot realize all of {ipa:?}: {warnings}. Supply revised IPA or explicitly allow approximate IPA."
            ));
        }
        eprintln!("warning: {warnings}");
    }
    let segments = tokenize_ipa(ipa);
    if !segments.iter().any(|s| s.ipa != "_") {
        return Err(format!("no playable segments in {ipa:?}"));
    }
    Ok(segments)
}

/// Convert each explicit sung IPA syllable using the engine's tokenizer and vowel inventory.
pub fn ipa_syllables(
    groups: &[String],
    body: BodyMix,
    allow: bool,
) -> Result<Vec<Syllable>, String> {
    groups
        .iter()
        .map(|group| {
            let mut segments = checked_ipa(group, allow)?;
            if segments.iter().any(|s| s.ipa == "_") {
                return Err(format!("a sung syllable cannot contain a pause: {group:?}"));
            }
            let vowel = |s: &Segment| is_vowel(&s.ipa, body);
            let is_syllabic = |s: &Segment| matches!(s.ipa.as_str(), "m" | "n" | "ŋ");
            let Some(center) = segments
                .iter()
                .position(vowel)
                .or_else(|| segments.iter().rposition(is_syllabic))
            else {
                return Err(format!(
                    "a sung syllable requires a vowel or syllabic nasal: {group:?}"
                ));
            };
            if segments[center + 1..].iter().any(vowel) {
                return Err(format!(
                    "separate the vowel nuclei into different sung syllables: {group:?}"
                ));
            }
            let coda = segments.split_off(center + 1);
            let nucleus = segments.pop().unwrap();
            Ok(Syllable {
                text: group.clone(),
                onset: segments,
                nucleus,
                coda,
                word_end: true,
                ..Default::default()
            })
        })
        .collect()
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Phrases {
    phrases: Vec<Phrase>,
    #[serde(default)]
    english_speech: bool,
    speech_rate: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Phrase {
    ipa: Option<String>,
    hangul: Option<String>,
    segments: Option<Vec<Segment>>,
    intonation: Intonation,
    pause: Option<f64>,
    pitch: Option<Vec<f64>>,
    #[serde(default)]
    devoiced_vowels: Vec<usize>,
    #[serde(default)]
    pitch_contour: Vec<[f64; 2]>,
}

/// Keep the Korean front end's timings, aspiration and coda transitions in the speech plan.
fn korean_segments(hangul: &str) -> Result<Vec<Segment>, String> {
    if hangul.chars().any(|c| c.is_alphanumeric() && !is_hangul(c)) {
        return Err(format!("expected Hangul, got {hangul:?}"));
    }
    let mut segments = Vec::new();
    for syllable in read_lyrics(hangul, &[&Korean]) {
        segments.extend(syllable.onset);
        segments.push(syllable.nucleus);
        segments.extend(syllable.coda);
        if let Some(last) = segments.last_mut() {
            last.word_end = Some(syllable.word_end);
        }
    }
    if segments.is_empty() {
        return Err(format!("no Hangul syllables in {hangul:?}"));
    }
    Ok(segments)
}

fn speech_ipa(ipa: &str, body: BodyMix, allow: bool) -> Result<(Vec<Segment>, Vec<usize>), String> {
    let mut clean = String::new();
    let mut devoiced = Vec::new();
    for c in ipa.chars() {
        if matches!(c, '\u{325}' | '\u{30a}')
            && !clean.ends_with(|last: char| last.is_whitespace() || ".,|[]/".contains(last))
        {
            let before = tokenize_ipa(&clean);
            if before
                .last()
                .is_some_and(|s| vowel_artic(&s.ipa, body).is_some())
            {
                let count: usize = before
                    .iter()
                    .filter(|s| is_vowel(&s.ipa, body))
                    .map(|s| {
                        1 + usize::from(onglide(&s.ipa).is_some())
                            + usize::from(offglide(&s.ipa).is_some())
                    })
                    .sum();
                devoiced.push(count - 1);
                continue;
            }
        }
        clean.push(c);
    }
    Ok((checked_ipa(&clean, allow)?, devoiced))
}

fn set_relative_pitch(
    segments: &mut [Segment],
    pitch: &[f64],
    profile: &VoiceProfile,
) -> Result<(), String> {
    let vowels: Vec<_> = segments
        .iter_mut()
        .filter(|s| is_vowel(&s.ipa, profile.body))
        .collect();
    if vowels.len() != pitch.len() || pitch.iter().any(|ratio| !(0.55..=1.55).contains(ratio)) {
        return Err(format!(
            "expected {} pitch ratios between 0.55 and 1.55, got {}",
            vowels.len(),
            pitch.len()
        ));
    }
    for (vowel, ratio) in vowels.into_iter().zip(pitch) {
        vowel.f0 = Some(profile.speech_hz * ratio);
    }
    Ok(())
}

pub fn speech(ctx: &Ctx, args: &[String]) -> Result<(), String> {
    let [input, output, flag, profile, options @ ..] = args else {
        return Err(
            "render voice <phrases.json> <out> --profile <voice.json> [--allow-approximate-ipa]"
                .into(),
        );
    };
    if flag != "--profile" || options.iter().any(|s| s != "--allow-approximate-ipa") {
        return Err("expected --profile <voice.json> [--allow-approximate-ipa]".into());
    }
    let profile = VoiceProfile::load(profile)?;
    let allow = !options.is_empty();
    let payload: Phrases = read_json(input)?;
    if payload.phrases.is_empty() {
        return Err("speech score has no phrases".into());
    }
    let rate = payload.speech_rate.unwrap_or(profile.speech_rate);
    if !(0.5..=3.0).contains(&rate) {
        return Err("speechRate must be between 0.5 and 3.0".into());
    }
    let mut options = PlanOptions {
        body: profile.body,
        t0: 0.07,
        rate: Some(rate),
        f0: Some(profile.speech_hz),
        accent: Some(profile.speech_accent),
        english_speech: payload.english_speech,
        ..Default::default()
    };
    let mut voice = HumanVoice::new(FS, profile.anatomy(), 2);
    voice.set_source(&SourcePatch {
        f0: Some(profile.speech_hz),
        ..profile.source
    });
    let (mut end, mut count) = (options.t0, 0);
    for phrase in payload.phrases {
        let timed = phrase.segments.is_some();
        let mut devoiced = phrase.devoiced_vowels;
        let mut segments = match (phrase.ipa, phrase.hangul, phrase.segments) {
            (Some(ipa), None, None) => {
                let (segments, marks) = speech_ipa(&ipa, profile.body, allow)?;
                devoiced.extend(marks);
                segments
            }
            (None, Some(hangul), None) => korean_segments(&hangul)?,
            (None, None, Some(segments)) => {
                for segment in &segments {
                    if !segment.dur.is_some_and(|x| (0.005..=3.0).contains(&x))
                        || segment.f0.is_some_and(|x| !(70.0..=750.0).contains(&x))
                    {
                        return Err("each timed segment needs 0.005–3 s duration and any F0 must be 70–750 Hz".into());
                    }
                    if segment.ipa != "_" {
                        let parsed = checked_ipa(&segment.ipa, false)?;
                        if parsed.len() != 1 || parsed[0].ipa != segment.ipa {
                            return Err(format!(
                                "expected one canonical IPA phone, got {:?}",
                                segment.ipa
                            ));
                        }
                    }
                }
                segments
            }
            _ => return Err("each phrase needs exactly one of ipa, hangul or segments".into()),
        };
        if let Some(pitch) = phrase.pitch {
            set_relative_pitch(&mut segments, &pitch, &profile)?;
        }
        options.intonation = Some(phrase.intonation);
        let mut plan = plan_utterance(&segments, &options);
        let first = plan
            .segments
            .first()
            .ok_or("speech phrase has no playable segments")?
            .t0;
        let vowels: Vec<_> = plan.segments.iter().filter(|s| s.kind == "vowel").collect();
        devoiced.sort_unstable();
        devoiced.dedup();
        for index in devoiced {
            let vowel = vowels
                .get(index)
                .ok_or("devoiced vowel index is outside the phrase")?;
            let ramp = ((vowel.t1 - vowel.t0) * 0.23).min(0.015);
            plan.gestures.push(
                Gesture::new(
                    vowel.t0 + ramp,
                    vowel.t1 - ramp,
                    ramp,
                    ramp,
                    8.0,
                    Targets::default().with(ControlKey::ABDUCTION, 0.65),
                )
                .label("devoiced vowel"),
            );
        }
        for (i, &[time, f0]) in phrase.pitch_contour.iter().enumerate() {
            if !(0.0..=(plan.end - first + 0.005)).contains(&time)
                || !(70.0..=750.0).contains(&f0)
                || i.checked_sub(1)
                    .is_some_and(|prev| time - phrase.pitch_contour[prev][0] < 0.008)
            {
                return Err("pitch contour must be in time order at least 8 ms apart, within the phrase and 70–750 Hz".into());
            }
            let left = i.checked_sub(1).map_or(0.018, |prev| {
                (time - phrase.pitch_contour[prev][0]).min(0.05)
            });
            let right = phrase
                .pitch_contour
                .get(i + 1)
                .map_or(0.018, |next| (next[0] - time).clamp(0.008, 0.05));
            let t = first + time;
            plan.gestures.push(
                Gesture::new(
                    t,
                    t + 0.001,
                    left,
                    right,
                    20.0,
                    Targets::default().with(ControlKey::F0, f0),
                )
                .label("reference pitch"),
            );
        }
        let pause = phrase.pause.unwrap_or(0.15);
        if !(0.0..=3.0).contains(&pause) || plan.end > 300.0 {
            return Err(
                "phrase pauses must be 0–3 s and total speech duration at most 300 s".into(),
            );
        }
        profile.apply_vowels(&mut plan.gestures);
        voice.schedule(&plan.gestures);
        end = plan.end;
        count += plan.segments.len();
        let next_lead = if timed { 0.06_f64.min(pause) } else { 0.0 };
        options.t0 = end + pause - next_lead;
    }
    let mut samples = vec![0.0; (FS * (end + 0.25)).ceil() as usize];
    render::render_blocks(&mut voice, &mut samples);
    let file = wav_name(output);
    ctx.write_wav(&file, &samples)?;
    println!(
        "{file}: {:.2} s, peak {:.3}, {count} speech segments",
        samples.len() as f64 / FS,
        peak(&samples)
    );
    Ok(())
}

/// Fit regularized vowel postures to measured F1/F2/F3 with Chimera's existing airway solver.
pub fn calibrate(args: &[String]) -> Result<(), String> {
    let [profile_path, targets_path, output_path] = args else {
        return Err("calibrate voice <voice.json> <formants.json> <out-voice.json>".into());
    };
    let mut profile = VoiceProfile::load(profile_path)?;
    let targets: BTreeMap<String, [f64; 3]> = read_json(targets_path)?;
    if targets.is_empty() {
        return Err("formant file has no vowel targets".into());
    }
    let body = profile.anatomy();
    let mut airway = HumanAirway::new(96000.0, body);
    let freqs: Vec<f64> = (0..420)
        .map(|i| 150.0_f64 * (5800.0_f64 / 150.0).powf(i as f64 / 419.0))
        .collect();
    let keys = [
        ArticKey::TbX,
        ArticKey::TbY,
        ArticKey::Jaw,
        ArticKey::LipAp,
        ArticKey::LipProt,
        ArticKey::LipWidth,
        ArticKey::Root,
        ArticKey::Larynx,
    ];
    let lo = [1.2, 5.0, 0.05, 0.12, 0.0, 0.0, -0.9, -1.3];
    let hi = [4.6, 8.8, 2.3, 2.0, 1.4, 1.0, 0.9, 1.3];
    let step = [0.20, 0.22, 0.15, 0.15, 0.12, 0.12, 0.14, 0.17];
    for (ipa, target) in targets {
        if target[0] < 150.0 || target[2] > 5500.0 || target.windows(2).any(|p| p[0] >= p[1]) {
            return Err(format!(
                "{ipa:?}: need three ascending formants within 150–5500 Hz"
            ));
        }
        let base = vowel_artic(&ipa, profile.body)
            .ok_or_else(|| format!("no calibrated vowel {ipa:?}"))?
            .apply_to(&NEUTRAL);
        let initial = keys.map(|k| base.get(k));
        let posture = |params: &[f64]| {
            let mut artic = base;
            for (&key, &x) in keys.iter().zip(params) {
                artic.set(key, x);
            }
            let tip = chimera::anatomy::human::rest_tip(artic.jaw, artic.tb_x, artic.tb_y);
            artic.tt_x = tip.x;
            artic.tt_y = tip.y;
            artic
        };
        let (before, _) = crate::calibrate::formants(&mut airway, &freqs, &posture(&initial));
        let cost = |params: &[f64]| {
            let (f, area) = crate::calibrate::formants(&mut airway, &freqs, &posture(params));
            if f.len() < 3 {
                return 50.0;
            }
            let floor = 0.22 * body.scale * body.scale;
            let closure = ((floor - area) / floor).max(0.0);
            let acoustic: f64 = f
                .iter()
                .zip(target)
                .zip([1.0, 1.0, 0.65])
                .map(|((&f, t), w)| w * (f / t).ln().powi(2))
                .sum();
            let regularization: f64 = params
                .iter()
                .zip(initial)
                .zip(step)
                .map(|((&x, initial), step)| 0.0005 * ((x - initial) / step).powi(2))
                .sum();
            acoustic + regularization + 0.8 * closure * closure
        };
        let fit = nelder_mead(
            cost,
            &initial,
            NelderMeadOpts {
                lo: Some(lo.to_vec()),
                hi: Some(hi.to_vec()),
                step: Some(step.to_vec()),
                max_iter: Some(320),
                tol: Some(1e-7),
            },
        );
        let (after, _) = crate::calibrate::formants(&mut airway, &freqs, &posture(&fit.x));
        let first_three = |f: &[f64]| {
            f.iter()
                .take(3)
                .map(|&x| x.round() as u32)
                .collect::<Vec<_>>()
        };
        println!(
            "{ipa}: {:?} -> {:?}, reference {:?}",
            first_three(&before),
            first_three(&after),
            target
        );
        let mut patch = ArticPatch::default();
        for (&key, &x) in keys.iter().zip(&fit.x) {
            patch.set(key, x);
        }
        profile.vowels.insert(ipa, patch);
    }
    let data = serde_json::to_string_pretty(&profile).map_err(|e| e.to_string())?;
    std::fs::write(output_path, data + "\n").map_err(|e| format!("{output_path}: {e}"))
}
