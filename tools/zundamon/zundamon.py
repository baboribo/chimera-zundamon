"""Render text and songs with a reference-calibrated Chimera voice."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from languages import language_code, phrase_specs, prepare_lyrics, song_syllables


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
NATIVE_SINGING = {"ja", "ko", "en-us", "ru", "cmn", "tr"}
DEMO_MELODY = (65, 67, 69, 70, 69, 67, 65, 64)


def run_engine(engine, *arguments, payload=None):
    environment = os.environ.copy()
    environment.setdefault("CHIMERA_DATA_DIR", str(ROOT / "public" / "data"))
    proc = subprocess.run(
        [engine.resolve(), *map(str, arguments)],
        input=json.dumps(payload, ensure_ascii=False) if payload is not None else None,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
        env=environment,
    )
    if proc.returncode:
        raise ValueError(proc.stderr.strip() or f"Chimera exited with code {proc.returncode}")
    if proc.stderr:
        print(proc.stderr.strip(), file=sys.stderr)
    return proc.stdout.strip()


def do_speech(args):
    lang = language_code(args.lang)
    phrases = []
    approximate = args.allow_approximate_ipa
    for item in phrase_specs(args.text, lang):
        phrase = {"intonation": item["intonation"]}
        if lang == "ko":
            phrase["hangul"] = item["text"]
        else:
            phrase["ipa"] = item["ipa"]
            if item.get("pitch"):
                phrase["pitch"] = item["pitch"]
        phrases.append(phrase)
    flags = ["--allow-approximate-ipa"] if approximate else []
    return run_engine(
        args.engine, "render", "voice", "-", args.output, "--profile", args.profile, *flags,
        payload={"phrases": phrases, "englishSpeech": lang.startswith("en-")},
    )


def read_notes(path, syllables):
    score = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(score, dict) or not {"notes", "bpm"} <= score.keys():
        raise ValueError("The score must contain bpm and notes")
    bpm, notes = score["bpm"], score["notes"]
    numeric = lambda value: type(value) in (float, int) and math.isfinite(value)
    if not isinstance(notes, list) or not numeric(bpm) or not 20 <= bpm <= 300:
        raise ValueError("BPM must be between 20 and 300 and notes must be a list")
    for note in notes:
        if not isinstance(note, list) or len(note) != 2 or not all(map(numeric, note)):
            raise ValueError("Each note must be [MIDI pitch, duration in beats]")
        if not (note[0] == 0 or 24 <= note[0] <= 96) or not 0 < note[1] <= 32:
            raise ValueError("Use MIDI 24–96 (0 for rests) and 0–32 positive beats per note")
    sounding = sum(midi > 0 for midi, _ in notes)
    if sounding != syllables:
        raise ValueError(f"The score has {sounding} sounding notes for {syllables} syllables")
    return {"bpm": bpm, "notes": notes}


def demo_notes(count):
    return {
        "bpm": 120,
        "notes": [[DEMO_MELODY[index % len(DEMO_MELODY)], 1.15 if index == count - 1 else 0.56]
                  for index in range(count)],
    }


def do_song(args):
    lang = language_code(args.lang)
    payload = {}
    if lang in NATIVE_SINGING:
        lyrics = prepare_lyrics(args.text, lang) if lang in {"ja", "ko"} else args.text
        native_lang = "tr" if lang == "tr" else "en"
        syllables = json.loads(run_engine(args.engine, "syllables", lyrics, native_lang))
        if not syllables:
            raise ValueError(f"No singable syllables found for {lang}")
        payload["syllables"] = syllables
        count = len(syllables)
    else:
        groups = [
            syllable
            for phrase in phrase_specs(args.text, lang, mode="song")
            for syllable in song_syllables(phrase["ipa"])
        ]
        payload.update(ipaSyllables=groups, allowApproximateIpa=args.allow_approximate_ipa)
        count = len(groups)
    if args.count:
        return f"{count} syllables"
    payload.update(read_notes(args.notes, count) if args.notes else demo_notes(count))
    with tempfile.TemporaryDirectory(prefix="chimera-score-") as folder:
        score = Path(folder) / "song.json"
        score.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return run_engine(args.engine, "render", "notes", score, args.output, "--profile", args.profile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    default_engine = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")) / "release" / (
        "chimera.exe" if os.name == "nt" else "chimera"
    )
    for name in ("speak", "sing"):
        command = commands.add_parser(name)
        command.add_argument("text", help="text, lyrics, or IPA")
        command.add_argument("--lang", required=True, help="language code, e.g. ko, ja, en, es, or ipa")
        command.add_argument("--output", "-o", type=Path, default=Path(f"{name}.wav"))
        command.add_argument("--engine", type=Path, default=default_engine)
        command.add_argument("--profile", type=Path, default=HERE / "normal.json")
        command.add_argument("--allow-approximate-ipa", action="store_true",
                             help="render the supported sounds and report unsupported IPA")
        if name == "sing":
            options = command.add_mutually_exclusive_group()
            options.add_argument("--notes", type=Path, help="JSON score with bpm and [MIDI, beats] notes")
            options.add_argument("--count", action="store_true", help="print the syllable count")
    args = parser.parse_args()
    try:
        if not args.engine.is_file():
            raise ValueError(f"Chimera is missing at {args.engine}. Build it with cargo build --release -p chimera-cli.")
        print(do_speech(args) if args.mode == "speak" else do_song(args))
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
