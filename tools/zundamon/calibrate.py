"""Measure reference speech and compare same-utterance renders. Requires NumPy and SciPy."""

import argparse
import json
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile
from scipy.spatial.distance import cdist


RATE = 16_000
FRAME = 640
HOP = 160
FFT_SIZE = 1024


@dataclass
class Analysis:
    duration: float
    f0: np.ndarray
    mel: np.ndarray
    centroid: np.ndarray

    @property
    def active_span(self):
        return min(self.duration, ((len(self.f0) - 1) * HOP + FRAME) / RATE)


def read_wave(path):
    sample_rate, pcm = wavfile.read(path)
    if np.issubdtype(pcm.dtype, np.signedinteger):
        samples = pcm.astype(np.float64) / -np.iinfo(pcm.dtype).min
    elif np.issubdtype(pcm.dtype, np.unsignedinteger):
        midpoint = (np.iinfo(pcm.dtype).max + 1) / 2
        samples = (pcm.astype(np.float64) - midpoint) / midpoint
    else:
        samples = pcm.astype(np.float64)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if not samples.size or not np.all(np.isfinite(samples)):
        raise ValueError(f"{path}: expected nonempty finite audio")
    duration = len(samples) / sample_rate
    common = gcd(sample_rate, RATE)
    samples = signal.resample_poly(samples, RATE // common, sample_rate // common)
    return duration, samples


def yin(frames, active):
    """First reliable minimum of the YIN cumulative-mean difference, 80–650 Hz."""
    min_lag, max_lag = RATE // 650, RATE // 80
    width = FRAME - max_lag
    lags = np.arange(1, max_lag + 1)
    f0 = np.zeros(len(frames))
    for index in np.flatnonzero(active):
        frame = frames[index]
        first = frame[:width]
        cross = signal.correlate(frame, first, mode="valid")[1:]
        energy = np.r_[0.0, np.cumsum(frame * frame)]
        diff = np.maximum(0, energy[width] + energy[lags + width] - energy[lags] - 2 * cross)
        cmnd = np.r_[1.0, diff * lags / np.maximum(1e-15, np.cumsum(diff))]
        good = np.flatnonzero(cmnd[min_lag:] < 0.15)
        if not len(good):
            continue
        lag = min_lag + good[0]
        while lag < max_lag and cmnd[lag + 1] < cmnd[lag]:
            lag += 1
        lag_estimate = float(lag)
        if lag < max_lag:
            before, center, after = cmnd[lag - 1 : lag + 2]
            curvature = before + after - 2 * center
            if curvature > 1e-12:
                lag_estimate += (before - after) / (2 * curvature)
        f0[index] = RATE / lag_estimate
    return f0


def analyze(path):
    duration, samples = read_wave(path)
    if len(samples) < FRAME:
        samples = np.pad(samples, (0, FRAME - len(samples)))
    frames = np.lib.stride_tricks.sliding_window_view(samples, FRAME)[::HOP]
    frames = frames - frames.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    active = rms > max(1e-5, rms.max() * 10 ** (-35 / 20))
    if not np.any(active):
        raise ValueError(f"{path}: no audible frames")
    start, end = np.flatnonzero(active)[[0, -1]]
    frames, active = (array[start : end + 1] for array in (frames, active))
    power = np.abs(np.fft.rfft(frames * np.hanning(FRAME), n=FFT_SIZE)) ** 2
    frequencies = np.fft.rfftfreq(FFT_SIZE, 1 / RATE)
    mel_frequencies = 2595 * np.log10(1 + frequencies / 700)
    edges = np.linspace(2595 * np.log10(1 + 100 / 700), 2595 * np.log10(1 + 7500 / 700), 34)
    left = (mel_frequencies - edges[:-2, None]) / (edges[1:-1, None] - edges[:-2, None])
    right = (edges[2:, None] - mel_frequencies) / (edges[2:, None] - edges[1:-1, None])
    bands = power @ np.maximum(0, np.minimum(left, right)).T
    relative_bands = bands / np.maximum(1e-15, bands.max(axis=1, keepdims=True))
    mel = 10 * np.log10(np.maximum(10 ** -5.5, relative_bands))
    centroid = power @ frequencies / np.maximum(1e-15, power.sum(axis=1))
    return Analysis(duration, yin(frames, active), mel, centroid)


def typical(values):
    if not len(values):
        return None
    return dict(zip(("p10", "median", "p90"), np.percentile(values, (10, 50, 90)).round(2).tolist()))


def summarize(items):
    voiced = [item.f0 > 0 for item in items]
    return {
        "duration_seconds": round(sum(item.duration for item in items), 3),
        "activity_span_seconds": round(sum(item.active_span for item in items), 3),
        "voiced_frames": int(sum(mask.sum() for mask in voiced)),
        "voiced_f0_hz": typical(np.concatenate([item.f0[mask] for item, mask in zip(items, voiced)])),
        "voiced_spectral_centroid_hz": typical(
            np.concatenate([item.centroid[mask] for item, mask in zip(items, voiced)])
        ),
    }


def align(reference, candidate):
    """Align the same phrase with a band around its normalized time axis."""
    size_r, size_c = len(reference.f0), len(candidate.f0)
    if max(size_r, size_c) > 1500:
        raise ValueError("paired clips must be at most 15 seconds of active audio")
    distance = cdist(reference.mel, candidate.mel, "cityblock") / reference.mel.shape[1]
    mismatch = (reference.f0[:, None] > 0) != (candidate.f0[None, :] > 0)
    distance += 3 * mismatch
    cost = np.full((size_r + 1, size_c + 1), np.inf)
    steps = np.zeros((size_r, size_c), dtype=np.int8)
    cost[0, 0] = 0.0
    radius = max(5, round(size_c * 0.25), int(np.ceil(size_c / size_r)))
    for row in range(size_r):
        center = round(row * (size_c - 1) / max(1, size_r - 1))
        for col in range(max(0, center - radius), min(size_c, center + radius + 1)):
            diagonal, vertical, horizontal = cost[row, col], cost[row, col + 1], cost[row + 1, col]
            if diagonal <= min(vertical, horizontal):
                previous, step = diagonal, 0
            elif vertical <= horizontal:
                previous, step = vertical, 1
            else:
                previous, step = horizontal, 2
            cost[row + 1, col + 1] = previous + distance[row, col]
            steps[row, col] = step
    if not np.isfinite(cost[-1, -1]):
        raise ValueError("the two clips have incompatible timings for alignment")
    row, col = size_r - 1, size_c - 1
    pairs = []
    while row >= 0 and col >= 0:
        pairs.append((row, col))
        step = steps[row, col]
        row -= step != 2
        col -= step != 1
    return np.array(pairs[::-1]).T


def compare(reference, candidate):
    r, c = align(reference, candidate)
    r_f0, c_f0 = reference.f0[r], candidate.f0[c]
    voiced = (r_f0 > 0) & (c_f0 > 0)
    return {
        "aligned_voicing_agreement": round(float(np.mean((r_f0 > 0) == (c_f0 > 0))), 3),
        "jointly_voiced_frames": int(voiced.sum()),
        "aligned_voiced_mel_absolute_error_db": round(
            float(np.mean(np.abs(reference.mel[r[voiced]] - candidate.mel[c[voiced]]))), 2
        ) if voiced.any() else None,
        "aligned_absolute_pitch_error_semitones": typical(
            np.abs(12 * np.log2(c_f0[voiced] / r_f0[voiced]))
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="The measurements describe acoustic differences. Speaker identity requires listening."
    )
    parser.add_argument("reference", nargs="+", type=Path, help="reference WAV files")
    parser.add_argument("--candidate", nargs="+", type=Path, help="rendered WAV files in the same order, with identical text")
    parser.add_argument("--output", type=Path, help="save the JSON report")
    args = parser.parse_args()
    if args.candidate and len(args.reference) != len(args.candidate):
        parser.error("supply one candidate WAV per reference for a same-utterance comparison")
    try:
        references = [analyze(path) for path in args.reference]
        result = {"reference": summarize(references), "reference_files": [path.name for path in args.reference]}
        if args.candidate:
            candidates = [analyze(path) for path in args.candidate]
            result["candidate"] = summarize(candidates)
            result["pairs"] = [
                {"reference": r_path.name, "candidate": c_path.name, **compare(reference, candidate)}
                for r_path, c_path, reference, candidate in zip(args.reference, args.candidate, references, candidates)
            ]
        report = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        if args.output:
            args.output.write_text(report, encoding="utf-8")
        else:
            print(report, end="")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
