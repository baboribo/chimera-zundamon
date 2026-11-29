"""Convert text to Chimera's pronunciation inputs, without generating audio."""

import os
import re
import shutil
import subprocess
import unicodedata
from functools import lru_cache


LANGUAGE_ALIASES = {
    "japanese": "ja", "ja-jp": "ja", "jp": "ja",
    "korean": "ko", "ko-kr": "ko", "kr": "ko",
    "english": "en-us", "en": "en-us", "en-uk": "en-gb",
    "chinese": "cmn", "zh": "cmn", "zh-cn": "cmn",
    "cantonese": "yue", "zh-yue": "yue", "zh-hk": "yue",
    "spanish": "es", "french": "fr-fr", "fr": "fr-fr", "german": "de",
    "portuguese": "pt", "pt-pt": "pt", "russian": "ru", "turkish": "tr",
}
PHRASES = re.compile(r"([^.!?。！？,，、;；\n|]+)([.!?。！？,，、;；\n|]*)")
IPA_PHRASES = re.compile(r"([^!?！？\n|]+)([!?！？\n|]*)")
PUNCTUATION = set(" \t\n'\"“”‘’「」『』（）()【】・:：…、，。！？,.;!?-~〜|/")
OPENJTALK_IPA = {
    "a": "a", "i": "i", "u": "ɯ", "e": "e", "o": "o",
    "b": "b", "by": "bʲj", "ch": "tɕ", "d": "d", "dy": "dʲj",
    "f": "ɸ", "g": "g", "gy": "gj", "h": "h", "hy": "ç",
    "j": "dʑ", "k": "k˭", "ky": "k˭ʲj", "m": "m", "my": "mʲj",
    "n": "n", "ny": "ɲ", "p": "p˭", "py": "p˭ʲj", "r": "ɾ", "ry": "ɾʲj",
    "s": "s", "sh": "ɕ", "t": "t˭", "ts": "ts˭", "ty": "t˭ʲj",
    "v": "v", "w": "w", "y": "j", "z": "z", "zy": "ʑ", "sil": ",", "pau": ",",
}
VOWELS = set("iyɨʉɯuɪʏʊeøɘɵɤoəɛœɜɞʌɔæɐaɶɑɒɝɚɿʅ")
IPA_MULTICHAR = ("tʃ", "dʒ", "ts", "dz", "pf", "tɕ", "dʑ", "tʂ", "dʐ", "aɪ", "aʊ", "ɔɪ", "eɪ", "oʊ")
IPA_BOUNDARIES = re.compile(r"[\s.,|/\[\]]+")
STRESS = {"ˈ", "ˌ", "'"}
AFTER_PHONE = set("ʰ˭ʲʱʷːˑ˞")


def language_code(language):
    code = language.lower().replace("_", "-")
    return LANGUAGE_ALIASES.get(code, code)


def _normalize(text):
    return unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")


def _hangul(character):
    return "\uac00" <= character <= "\ud7a3"


def _kana(character):
    return "\u3041" <= character <= "\u3096" or "\u30a1" <= character <= "\u30fa" or character == "ー"


def _require_script(text, name, matches):
    unsupported = sorted({c for c in text if c not in PUNCTUATION and not c.isspace() and not matches(c)})
    if unsupported:
        raise ValueError(f"{name} input has characters the native front end cannot read: {''.join(unsupported)}")


def _openjtalk():
    try:
        import pyopenjtalk
    except ImportError as error:
        raise ValueError("Japanese text reading requires `python -m pip install pyopenjtalk-plus`") from error
    return pyopenjtalk


def _japanese_dictionary_input(text):
    # Delimit the character name so 「はず」 in 「僕はずんだもん」 is not read as はず.
    return text.replace("ずんだもん", "ズンダモン")


def prepare_lyrics(text, language):
    """Return script-specific lyrics for the native Japanese or Korean front end."""
    code = language_code(language)
    lyrics = _normalize(text)
    if code == "ko":
        _require_script(lyrics, "Korean", _hangul)
    elif code == "ja":
        if any(not _kana(c) and c not in PUNCTUATION and not c.isspace() for c in lyrics):
            # Keep punctuation and line boundaries, which Chimera uses to mark phrase ends.
            words = []
            previous = 0
            for match in PHRASES.finditer(lyrics):
                words.append(lyrics[previous:match.start()])
                words.append(_openjtalk().g2p(_japanese_dictionary_input(match.group(1)), kana=True, predict_nani=False))
                words.append(match.group(2))
                previous = match.end()
            words.append(lyrics[previous:])
            lyrics = "".join(words)
        _require_script(lyrics, "Japanese", _kana)
    else:
        raise ValueError(f"{language!r} is not a native Japanese or Korean lyrics language")
    if not any((_hangul if code == "ko" else _kana)(c) for c in lyrics):
        raise ValueError("The lyrics contain no readable syllables")
    return lyrics


def _japanese_phones(text):
    reader = _openjtalk()
    text = _japanese_dictionary_input(text)
    phones = []
    group = 0
    try:
        labels = reader.g2p_prosody(text, format="Prefix", predict_nani=False)
    except (ValueError, RuntimeError):
        # A full-context label can fail to align for unusual text while the basic reading is usable.
        return [(phone, None) for phone in reader.g2p(text, predict_nani=False).split()]
    for label in labels:
        if label == "#":
            group += 1
        elif label == "_":
            phones.append(("pau", None))
        elif label.startswith(("H_", "L_")):
            step = (1.5 if label[0] == "H" else -1.2) - min(group * 0.25, 1.25)
            phones.append((label[2:], step))
    return phones


def _japanese_ipa(text, question):
    phones = _japanese_phones(text)
    ipa = []
    pitches = []
    voiced = []
    geminate = False
    for index, (phone, step) in enumerate(phones):
        following = phones[index + 1][0] if index + 1 < len(phones) else "sil"
        if phone == "N":
            # A moraic nasal anticipates the place of the following consonant.
            if following.startswith(("m", "b", "p", "f", "v")):
                ipa.append("m")
            elif following.startswith(("n", "t", "d", "s", "z", "j", "ch", "r")):
                ipa.append("n")
            elif following.startswith(("k", "g")):
                ipa.append("ŋ")
            else:
                ipa.append("ɴ")
        elif phone == "cl":
            if following in {"pau", "sil", "N", "cl"}:
                ipa.append("ʔ")
            else:
                geminate = True
        elif phone in "AEIOU" and len(phone) == 1:
            # Keep OpenJTalk's devoicing visible to Chimera's unsupported-mark diagnostics.
            ipa.append(OPENJTALK_IPA[phone.lower()] + "\u0325")
            pitches.append(step)
            voiced.append(False)
        elif phone in OPENJTALK_IPA:
            mapped = OPENJTALK_IPA[phone]
            if geminate:
                # Japanese /Q/ lengthens the place of the following consonant.
                # For palatal sequences the length belongs to the stop, before the glide.
                mapped = mapped[:-1] + "ːj" if mapped.endswith("j") and len(mapped) > 1 else mapped + "ː"
                geminate = False
            vowel = phone in {"a", "i", "u", "e", "o"}
            if vowel and ipa and ipa[-1] == mapped and pitches[-1] == step:
                ipa[-1] += "ː"
            else:
                ipa.append(mapped)
                if vowel:
                    pitches.append(step)
                    voiced.append(True)
        else:
            raise ValueError(f"Unmapped OpenJTalk phoneme {phone!r}")
    ratios = []
    if pitches and all(step is not None for step in pitches):
        if question and any(voiced):
            last_voiced = max(i for i, is_voiced in enumerate(voiced) if is_voiced)
            pitches[last_voiced] = max(pitches[last_voiced] + 2.2, 1.8)
        ratios = [round(2 ** (step / 12), 5) for step in pitches]
    return "".join(ipa).strip(","), ratios


@lru_cache(maxsize=16)
def _espeak_backend(language):
    try:
        import espeakng_loader
        from phonemizer.backend import EspeakBackend
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
    except ImportError:
        return None
    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    os.environ.setdefault("ESPEAK_DATA_PATH", str(os.path.dirname(espeakng_loader.get_data_path())))
    try:
        return EspeakBackend(language, with_stress=True)
    except RuntimeError as error:
        raise ValueError(str(error)) from error


def _espeak_ipa(text, language):
    backend = _espeak_backend(language)
    if backend is not None:
        ipa = backend.phonemize([text], strip=True)[0]
    else:
        executable = shutil.which("espeak-ng") or shutil.which("espeak")
        if executable is None:
            raise ValueError("This language requires eSpeak NG or `python -m pip install phonemizer espeakng-loader`")
        result = subprocess.run(
            [executable, "-q", "--ipa", "-v", language, "--stdin"], input=text,
            text=True, capture_output=True, check=False,
        )
        if result.returncode:
            raise ValueError(result.stderr.strip() or f"eSpeak could not read {language!r}")
        ipa = result.stdout
    if re.search(r"\([a-z][a-z-]*\)", ipa):
        raise ValueError(f"eSpeak changed pronunciation language within {text!r}: {ipa}")
    # eSpeak sometimes marks a juncture with a terminal hyphen (e.g. French lə-).
    clean = re.sub(r"(?<=\S)-(?=\s|$)", "", ipa.replace("\u200d", ""))
    return " ".join(clean.split())


def phrase_specs(text, language, mode="speech"):
    """Return phrase text, IPA and intonation. Empty IPA requests a native script front end."""
    if mode not in {"speech", "song"}:
        raise ValueError(f"Unknown mode {mode!r}")
    code = language_code(language)
    normalized = unicodedata.normalize("NFC", text) if code == "ipa" else _normalize(text)
    result = []
    for match in (IPA_PHRASES if code == "ipa" else PHRASES).finditer(normalized):
        phrase, punctuation = (part.strip() for part in match.groups())
        if not phrase or all(c in PUNCTUATION for c in phrase):
            continue
        question = "?" in punctuation or "？" in punctuation
        pitch = []
        if code == "ko" or (code == "ja" and mode == "song"):
            phrase, ipa = prepare_lyrics(phrase, code), ""
        elif code == "ja":
            ipa, pitch = _japanese_ipa(phrase, question)
        elif code == "ipa":
            ipa = phrase
        else:
            ipa = _espeak_ipa(phrase, code)
        if not ipa and code != "ko" and not (code == "ja" and mode == "song"):
            raise ValueError(f"No phonemes for {phrase!r} with language {code!r}")
        data = {"text": phrase, "ipa": ipa, "intonation": "question" if question else "statement"}
        if pitch:
            data["pitch"] = pitch
        result.append(data)
    if not result:
        raise ValueError("The input contains no readable phrases")
    return result


def _phonemes(word):
    """Keep IPA modifiers and ties with their phones while finding song nuclei."""
    normalized = unicodedata.normalize("NFD", word)
    tokens = []
    index = 0
    while index < len(normalized):
        character = normalized[index]
        if character in AFTER_PHONE or unicodedata.combining(character):
            if tokens:
                tokens[-1] += character
            else:
                tokens.append(character)
        else:
            pair = next((p for p in IPA_MULTICHAR if normalized.startswith(p, index)), None)
            if index + 2 < len(normalized) and normalized[index + 1] in "\u035c\u0361":
                tokens.append(normalized[index:index + 3])
                index += 2
            elif pair:
                tokens.append(pair)
                index += len(pair) - 1
            else:
                tokens.append(character)
        index += 1
    return tokens


def song_syllables(ipa):
    """Group fallback IPA into one string per note. A dot explicitly splits syllables."""
    syllables = []
    for word in filter(None, IPA_BOUNDARIES.split(ipa)):
        phones = _phonemes(word)
        nuclei = [i for i, p in enumerate(phones) if (p[0] in VOWELS and "\u032f" not in p) or "\u0329" in p]
        if not nuclei:
            raise ValueError(f"No vowel or syllabic consonant in IPA word {word!r}")
        start = 0
        for left, right in zip(nuclei, nuclei[1:]):
            stress = next((i for i in range(left + 1, right) if phones[i] in STRESS), None)
            if stress is None:
                boundary = max(left + 1, right - 1)
            elif stress == right - 1:
                # eSpeak can put the stress before the vowel, after its onset.
                boundary = max(left + 1, stress - 1)
            else:
                boundary = stress
            syllables.append("".join(phones[start:boundary]))
            start = boundary
        syllables.append("".join(phones[start:]))
    if not syllables:
        raise ValueError("The IPA contains no singable syllables")
    return syllables
