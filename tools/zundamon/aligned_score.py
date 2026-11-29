"""Convert a local VOICEVOX AudioQuery or reference analysis to a Chimera speech score."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean


# VOICEVOX 0.17's decoder predicts one frame per 256 internal samples at 24 kHz.
FRAME_RATE = 24000 / 256
MIN_PITCH = 70
MAX_PITCH = 750
VOWELS = {"a": "a", "i": "i", "u": "ɯ", "e": "e", "o": "o"}
ONSETS = {
    "b": "b", "by": "b j", "ch": "tɕ", "d": "d", "dy": "d j", "f": "ɸ",
    "g": "g", "gw": "g w", "gy": "g j", "h": "h", "hy": "ç", "j": "dʑ",
    "k": "k", "kw": "k w", "ky": "k j", "m": "m", "my": "m j", "n": "n",
    "ny": "ɲ", "p": "p", "py": "p j", "r": "ɾ", "ry": "ɾ j", "s": "s",
    "sh": "ɕ", "t": "t", "ts": "ts", "ty": "t j", "v": "v", "w": "w",
    "y": "j", "z": "z", "zy": "ʑ",
}
VOICELESS_STOPS = {"k", "p", "t", "ts", "tɕ"}


def field(data, name, default=None):
    head, *tail = name.split("_")
    camel = head + "".join(part.title() for part in tail)
    return data.get(name, data.get(camel, default))


def number(value, name, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    if not math.isfinite(value) or (minimum is not None and value < minimum):
        bound = "" if minimum is None else f" and at least {minimum}"
        raise ValueError(f"{name} must be finite{bound}")
    return value


def nasal_before(onset):
    if onset in {"b", "by", "m", "my", "p", "py"}:
        return "m"
    if onset in {"ch", "d", "dy", "j", "n", "ny", "r", "ry", "t", "ts", "ty", "z", "zy"}:
        return "n"
    if onset in {"g", "gy", "gw", "k", "ky", "kw"}:
        return "ŋ"
    return "ɴ"


def sample_contour(track, start, stop):
    points = []
    previous = float("-inf")
    for at, hz in track:
        if not start <= at < stop or not MIN_PITCH <= hz <= MAX_PITCH:
            continue
        if at - previous >= 0.0199:
            points.append([round(at - start, 5), round(hz, 1)])
            previous = at
    return points


def aligned_score(payload, *, contour=True, upspeak=True):
    if not isinstance(payload, dict):
        raise ValueError("expected a JSON object containing an AudioQuery")
    query = payload.get("query", payload)
    accent_phrases = field(query, "accent_phrases")
    if not isinstance(accent_phrases, list) or not accent_phrases:
        raise ValueError("AudioQuery has no accent phrases")

    speed = number(field(query, "speed_scale", 1), "speed scale")
    if not speed:
        raise ValueError("speed scale must be positive")
    pitch_scale = number(field(query, "pitch_scale", 0), "pitch scale", minimum=None)
    intonation = number(field(query, "intonation_scale", 1), "intonation scale")

    def duration(value, name):
        return round(round(number(value, name) * FRAME_RATE) / speed) / FRAME_RATE

    # Keep accent phrases in one breath group until an explicit pause or question.
    breath_groups = []
    current = []
    for phrase in accent_phrases:
        moras = phrase.get("moras")
        if not isinstance(moras, list) or not moras:
            raise ValueError("accent phrase has no moras")
        current.extend(moras)
        question = field(phrase, "is_interrogative", False)
        last = moras[-1]
        last_vowel = last["vowel"]
        last_pitch = last.get("pitch", 0)
        if upspeak and question and last_pitch > 0 and (last_vowel in VOWELS or last_vowel == "N"):
            current.append({
                "vowel": last_vowel,
                "vowel_length": 0.15,
                "pitch": min(last_pitch + 0.3, 6.5),
            })
        pause = field(phrase, "pause_mora")
        if question or pause:
            pause_length = duration(field(pause, "vowel_length"), "pause length") if pause else 0
            breath_groups.append((current, question, pause_length))
            current = []
    if current:
        breath_groups.append((current, False, 0))

    pitch_center = mean(
        [mora["pitch"] for moras, _, _ in breath_groups for mora in moras if mora.get("pitch", 0) > 0]
        or [0]
    )
    pitch_multiplier = 2 ** pitch_scale
    track = payload.get("pitch", []) if contour else []
    if not isinstance(track, list):
        raise ValueError("measured pitch must have [time, Hz] entries")
    track = sorted((number(at, "pitch time"), number(hz, "measured pitch")) for at, hz in track)
    groups = []
    start = duration(field(query, "pre_phoneme_length", 0.1), "pre-phoneme length")
    for moras, question, pause in breath_groups:
        segments = []
        devoiced = []
        vowel_index = 0
        closure = 0.0
        for index, mora in enumerate(moras):
            consonant = mora.get("consonant")
            vowel = mora["vowel"]
            length = duration(field(mora, "vowel_length"), "vowel length")
            next_onset = moras[index + 1].get("consonant") if index + 1 < len(moras) else None
            if vowel == "cl":
                # Merge the sokuon's closure into the following stop or fricative.
                closure += length
                continue
            if consonant:
                if consonant not in ONSETS:
                    raise ValueError(f"unsupported VOICEVOX consonant {consonant!r}")
                length_c = duration(field(mora, "consonant_length"), "consonant length")
                first, *glides = ONSETS[consonant].split()
                if consonant == "n" and vowel.lower() == "i":
                    first = "ɲ"
                follows_nasal = index > 0 and moras[index - 1]["vowel"] == "N"
                if (follows_nasal and first in {"b", "d", "g"}
                        and segments and segments[-1]["ipa"] == nasal_before(consonant)):
                    # Chimera's velum seals late into a voiced stop. Preserve the total span
                    # while giving short stops enough time to release orally after the nasal.
                    nasal = segments[-1]
                    transfer = min(0.02, nasal["dur"] * 0.3, max(0.0, 0.06 - length_c))
                    nasal["dur"] -= transfer
                    length_c += transfer
                glide_length = min(length_c * 0.3, 0.034) if glides else 0
                onset = {"ipa": first, "dur": length_c + closure - glide_length}
                if first in VOICELESS_STOPS:
                    onset["aspirated"] = False
                if glides == ["j"] and consonant != "gy":
                    onset["palatalized"] = True
                if onset["dur"] > 0:
                    segments.append(onset)
                if glide_length > 0:
                    segments.append({"ipa": glides[0], "dur": glide_length})
            elif closure:
                segments.append({"ipa": "ʔ", "dur": closure})
            closure = 0.0
            if length <= 0:
                continue
            if vowel == "N":
                symbol = nasal_before(next_onset)
            elif vowel.lower() in VOWELS:
                symbol = VOWELS[vowel.lower()]
                if vowel.isupper():
                    devoiced.append(vowel_index)
                vowel_index += 1
            else:
                raise ValueError(f"unsupported VOICEVOX vowel {vowel!r}")
            segment = {"ipa": symbol, "dur": length}
            pitch = number(mora.get("pitch", 0), "mora log pitch")
            if pitch > 0 and (vowel == "N" or not vowel.isupper()):
                f0 = math.exp(pitch_multiplier * ((pitch - pitch_center) * intonation + pitch_center))
                if MIN_PITCH <= f0 <= MAX_PITCH:
                    segment["f0"] = round(f0, 1)
            segments.append(segment)
        if closure:
            segments.append({"ipa": "ʔ", "dur": closure})
        if not segments:
            raise ValueError("breath group has no timed phonemes")
        stop = start + sum(segment["dur"] for segment in segments)
        group = {
            "segments": segments,
            "intonation": "question" if question else "statement",
            "pause": round(pause, 6),
        }
        if devoiced:
            group["devoicedVowels"] = devoiced
        points = sample_contour(track, start, stop)
        if points:
            group["pitchContour"] = points
        groups.append(group)
        start = stop + pause
    return {"phrases": groups, "speechRate": 1.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_query", type=Path, help="official AudioQuery JSON or an analysis with query and pitch fields")
    parser.add_argument("output", type=Path, help="Chimera speech score JSON")
    parser.add_argument("--no-contour", action="store_true", help="use only the query's per-mora pitch targets")
    parser.add_argument("--no-upspeak", action="store_true", help="omit the VOICEVOX decoder's optional final question rise")
    args = parser.parse_args()
    try:
        payload = json.loads(args.audio_query.read_text(encoding="utf-8"))
        score = aligned_score(payload, contour=not args.no_contour, upspeak=not args.no_upspeak)
        args.output.write_text(json.dumps(score, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (AttributeError, KeyError, OSError, OverflowError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
