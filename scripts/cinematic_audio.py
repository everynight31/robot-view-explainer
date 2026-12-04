"""Create an offline, time-aligned Mandarin narration and quiet original cues (PCM WAV)."""

from __future__ import annotations

import base64
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

RATE = 48000

# Narration and file names are read as JSON data, never interpolated into PowerShell.
_SAPI = r"""
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$rows = (Get-Content -LiteralPath $env:ROBOT_VIEW_AUDIO_JOB -Raw -Encoding UTF8 | ConvertFrom-Json)
Add-Type -AssemblyName System.Speech
$voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $available = $voice.GetInstalledVoices() | Where-Object {
        $_.Enabled -and $_.VoiceInfo.Culture.Name -in @('zh-CN','zh-TW','zh-SG','zh-Hans','zh-Hant')
    } | Select-Object -First 1
    if ($null -eq $available) { throw 'No local Mandarin Windows speech voice' }
    $name = $available.VoiceInfo.Name
    $voice.SelectVoice($name)
    $voice.Rate = 1
    foreach ($row in $rows) {
        $voice.SetOutputToWaveFile([string]$row.file)
        try { $voice.Speak([string]$row.text) } finally { $voice.SetOutputToNull() }
    }
    [Console]::Write($name)
} finally { $voice.Dispose() }
"""


def _process(args, timeout, env=None):
    result = subprocess.run(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        timeout=timeout,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode:
        message = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(message[-1400:] or f"音频程序退出码 {result.returncode}")
    return result.stdout.decode("utf-8-sig", errors="replace").strip()


def _synthesize(cues, directory):
    samples = [
        (directory / f"speech-{i:03}.wav", line) for i, (_, _, line) in enumerate(cues)
    ]
    if sys.platform == "win32" and shutil.which("powershell"):
        job = directory / "cues.json"
        job.write_text(
            json.dumps(
                [{"file": str(p), "text": s} for p, s in samples], ensure_ascii=False
            ),
            encoding="utf-8",
        )
        command = base64.b64encode(_SAPI.encode("utf-16le")).decode("ascii")
        speaker = _process(
            [
                shutil.which("powershell"),
                "-NoProfile",
                "-NonInteractive",
                "-EncodedCommand",
                command,
            ],
            max(45, len(cues) * 15),
            {**os.environ, "ROBOT_VIEW_AUDIO_JOB": str(job)},
        )
    elif shutil.which("espeak-ng"):
        speaker = "eSpeak NG (cmn)"
        for path, line in samples:
            text_file = path.with_suffix(".txt")
            text_file.write_text(line, encoding="utf-8")
            _process(
                [
                    shutil.which("espeak-ng"),
                    "-v",
                    "cmn",
                    "-b",
                    "1",
                    "-s",
                    "175",
                    "-w",
                    str(path),
                    "-f",
                    str(text_file),
                ],
                30,
            )
    else:
        raise RuntimeError("未发现离线普通话语音引擎，可提供已配好的 PCM WAV")
    return [path for path, _ in samples], speaker


def _load_pcm(path):
    with wave.open(str(path), "rb") as wav:
        channels, width, rate, count, kind, _ = wav.getparams()
        if (
            kind != "NONE"
            or width not in (1, 2, 3, 4)
            or rate <= 0
            or channels < 1
            or count == 0
        ):
            raise ValueError("请提供非空的整数 PCM WAV 录音")
        buf = wav.readframes(count)
    if width == 1:
        mono = (np.frombuffer(buf, np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 3:
        octets = np.frombuffer(buf, np.uint8).reshape(-1, 3).astype(np.int32)
        value = octets[:, 0] | (octets[:, 1] << 8) | (octets[:, 2] << 16)
        mono = ((value ^ (1 << 23)) - (1 << 23)).astype(np.float32) / (1 << 23)
    else:
        mono = np.frombuffer(buf, "<i2" if width == 2 else "<i4").astype(np.float32) / (
            1 << (width * 8 - 1)
        )
    mono = mono.reshape(-1, channels).mean(axis=1)
    if rate != RATE:
        xs = (
            np.arange(max(1, round(len(mono) * RATE / rate)), dtype=np.float64)
            * rate
            / RATE
        )
        mono = np.interp(xs, np.arange(len(mono)), mono).astype(np.float32)
    return mono


def _save(path, samples):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(
            np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
        )


def _trim(speech):
    volume = np.abs(speech)
    active = np.flatnonzero(volume > max(0.002, float(volume.max()) * 0.014))
    if not len(active):
        raise ValueError("本地引擎返回了静音，无法生成解说")
    return speech[
        max(0, active[0] - round(0.015 * RATE)) : min(
            len(speech), active[-1] + round(0.035 * RATE) + 1
        )
    ]


def _ffmpeg_path(explicit):
    if explicit:
        return str(explicit)
    if shutil.which("ffmpeg"):
        return shutil.which("ffmpeg")
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None


def _fit(speech, capacity, directory, ffmpeg):
    original = len(speech)
    if original <= capacity:
        return speech, 1.0
    speed = original / capacity
    encoder = _ffmpeg_path(ffmpeg)
    if not encoder:
        raise RuntimeError(
            "解说超过字幕时段。请提供 FFmpeg 以保持音调地加速，或缩短该句"
        )
    # atempo accepts stable 0.5–2 factors on older FFmpeg builds.
    factors = []
    remainder = speed
    while remainder > 2:
        factors.append(2.0)
        remainder /= 2
    factors.append(remainder)
    before, after = directory / "before.wav", directory / "after.wav"
    _save(before, speech)
    _process(
        [
            encoder,
            "-v",
            "error",
            "-y",
            "-i",
            str(before),
            "-af",
            ",".join(f"atempo={n:.9f}" for n in factors),
            "-c:a",
            "pcm_s16le",
            str(after),
        ],
        45,
    )
    fitted = _load_pcm(after)
    # atempo's last window can exceed the slot by a few milliseconds.
    if len(fitted) > capacity:
        fitted = fitted[:capacity].copy()
        fade = min(len(fitted), round(0.012 * RATE))
        fitted[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return fitted, speed


def _effects(duration, cues):
    count = round(duration * RATE)
    t = np.arange(count, dtype=np.float32) / RATE
    # Soft fan/room tone and short synthetic sonar marks. No sampled reference audio.
    audio = (
        0.0018 * np.sin(2 * np.pi * 72 * t) + 0.0008 * np.sin(2 * np.pi * 144 * t + 0.4)
    ).astype(np.float32)
    last = -10.0
    for i, (start, _, _) in enumerate(cues):
        if start - last < 3:
            continue
        last = start
        off = round(start * RATE)
        length = min(round(0.31 * RATE), count - off)
        if length <= 0:
            continue
        local = np.arange(length, dtype=np.float32) / RATE
        envelope = np.minimum(local / 0.014, 1.0) * np.exp(-local * 15)
        audio[off : off + length] += envelope * (
            0.029 * np.sin(2 * np.pi * (540 + 35 * (i % 3)) * local)
            + 0.010 * np.sin(2 * np.pi * 810 * local)
        )
    for off in np.arange(1.8, duration, 4.2):
        idx = round(off * RATE)
        length = min(round(0.15 * RATE), count - idx)
        local = np.arange(length, dtype=np.float32) / RATE
        audio[idx : idx + length] += (
            0.009
            * np.sin(2 * np.pi * (790 * local + 360 * local**2))
            * np.sin(np.pi * local / 0.15) ** 2
        )
    fade = min(count // 2, round(0.09 * RATE))
    if fade:
        audio[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        audio[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return audio


def _music(duration, marks=(), bpm=100):
    """Original synthesized bed: soft kick, ticking hats, sub bass and a pad.

    Chapter marks get a short riser and an impact so cuts land on the music.
    """
    count = round(duration * RATE)
    out = np.zeros(count, dtype=np.float32)
    rng = np.random.default_rng(31)
    beat = 60.0 / bpm

    def add(sig, at, gain):
        i = round(at * RATE)
        if 0 <= i < count:
            n = min(len(sig), count - i)
            out[i : i + n] += sig[:n] * gain

    def tt(d):
        return np.arange(round(d * RATE), dtype=np.float32) / RATE

    t = tt(0.35)
    kick = np.sin(2 * np.pi * np.cumsum(48 + 90 * np.exp(-t * 30)) / RATE) * np.exp(-t * 9)
    t = tt(0.04)
    hat = rng.standard_normal(len(t)).astype(np.float32)
    hat = (hat - np.convolve(hat, np.ones(4) / 4, mode="same")) * np.exp(-t * 110)
    roots = (55.0, 43.65, 65.41, 49.0)
    chords = ((220, 261.6, 329.6), (174.6, 220, 261.6), (196, 261.6, 329.6), (196, 246.9, 293.7))
    bar = 4 * beat
    n_beats = int(duration / beat) + 1
    for b in range(n_beats):
        at = b * beat
        add(kick, at, 0.32 if b % 4 == 0 else 0.22)
        add(hat, at + beat / 2, 0.05)
        add(hat, at + beat / 4, 0.02)
        add(hat, at + 3 * beat / 4, 0.02)
        r = roots[int(at // bar) % 4]
        tb = tt(beat * 0.45)
        bass = np.sin(2 * np.pi * r * tb) * np.minimum(1, tb / 0.01) * np.exp(-tb * 4)
        add(bass.astype(np.float32), at + beat / 2, 0.16)
    for k in range(int(duration / bar) + 1):
        at = k * bar
        tp = tt(bar + 0.2)
        ch = chords[k % 4]
        pad = sum(np.sin(2 * np.pi * f * tp + i) + 0.5 * np.sin(2 * np.pi * f * 1.003 * tp) for i, f in enumerate(ch))
        env = np.minimum(1, tp / 0.6) * np.minimum(1, (bar + 0.2 - tp) / 0.6)
        add((pad * env / 6).astype(np.float32), at, 0.06)
    for m in marks:
        tr = tt(0.8)
        noise = rng.standard_normal(len(tr)).astype(np.float32)
        noise = np.convolve(noise, np.ones(6) / 6, mode="same") * (tr / 0.8) ** 2
        add(noise, m - 0.8, 0.08)
        ti = tt(1.2)
        boom = np.sin(2 * np.pi * np.cumsum(32 + 60 * np.exp(-ti * 7)) / RATE) * np.exp(-ti * 3)
        add(boom.astype(np.float32), m, 0.30)
    fade = min(count // 2, round(1.2 * RATE))
    if fade:
        out[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32) ** 2
    return out


def build_audio(
    cues,
    duration,
    output,
    *,
    narration=None,
    voice="auto",
    effects=True,
    ffmpeg=None,
    music=False,
    marks=(),
):
    """Render 48 kHz mono WAV. Cue times are seconds on the final video timeline.

    A supplied PCM WAV is already timed to the film. Otherwise voice='auto' uses
    local Mandarin synthesis if possible, 'required' fails without voice, and
    'none' produces effects or silence. Returns JSON-compatible production facts.
    """
    if not math.isfinite(duration) or duration <= 0 or round(duration * RATE) < 1:
        raise ValueError("音轨时长必须为正数")
    if voice not in ("auto", "required", "none"):
        raise ValueError("voice 需要是 auto、required 或 none")
    rows = []
    previous = 0.0
    for a, b, line in cues:
        if not (
            math.isfinite(a)
            and math.isfinite(b)
            and 0 <= previous <= a < b <= duration + 0.00001
        ):
            raise ValueError("解说时段需按时间排序、互不重叠并位于成片范围内")
        if not isinstance(line, str) or not line.strip():
            raise ValueError("解说词不能为空")
        rows.append((float(a), float(min(b, duration)), line.strip()))
        previous = b
    bed = (
        _effects(duration, rows)
        if effects
        else np.zeros(round(duration * RATE), dtype=np.float32)
    )
    bed_music = _music(duration, marks) if music else None
    output = Path(output).resolve()
    if narration is not None and Path(narration).resolve() == output:
        raise ValueError("混音输出需要和提供的配音文件使用不同路径")
    output.parent.mkdir(parents=True, exist_ok=True)
    status = {
        "mode": "effects" if effects else "silence",
        "speaker": None,
        "effects": bool(effects),
        "music": bool(music),
        "sample_rate_hz": RATE,
        "segments": [],
        "warnings": [],
    }
    with tempfile.TemporaryDirectory(prefix=".robot-audio-", dir=output.parent) as tmp:
        directory = Path(tmp)
        if narration:
            speech = _load_pcm(narration)
            if len(speech) > len(bed):
                raise ValueError("提供的配音比成片更长，请先对齐到成片时间线")
            if np.max(np.abs(speech)) < 0.001:
                raise ValueError("提供的录音是静音")
            bed[: len(speech)] += speech
            status.update(mode="provided", speaker=Path(narration).name)
        elif voice != "none" and rows:
            try:
                paths, speaker = _synthesize(rows, directory)
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                if voice == "required":
                    raise RuntimeError(f"无法合成必需的普通话解说：{exc}") from exc
                status["warnings"].append(f"离线配音不可用，已使用底轨：{exc}")
            else:
                for (a, b, _), path in zip(rows, paths):
                    offset = round(a * RATE)
                    capacity = round(b * RATE) - offset
                    if capacity < 1:
                        raise ValueError("解说时段短于音频采样间隔")
                    speech, tempo = _fit(
                        _trim(_load_pcm(path)), capacity, directory, ffmpeg
                    )
                    peak = float(np.max(np.abs(speech)))
                    bed[offset : offset + len(speech)] += speech * min(
                        1.8, 0.80 / max(peak, 0.001)
                    )
                    status["segments"].append(
                        {
                            "start_s": round(a, 5),
                            "spoken_end_s": round(a + len(speech) / RATE, 5),
                            "slot_end_s": round(b, 5),
                            "tempo": round(tempo, 3),
                        }
                    )
                    if tempo > 1.65:
                        status["warnings"].append(
                            f"{a:.2f} 秒处需加速至 {tempo:.2f} 倍，可缩短该句解说"
                        )
                status.update(mode="synthesized", speaker=speaker)
        elif voice == "required":
            raise ValueError("需提供至少一句解说或已配好的 WAV")
        if bed_music is not None:
            # Duck the bed under spoken lines so narration stays in front.
            duck = np.ones(len(bed), dtype=np.float32)
            spans = [
                (s["start_s"], s["spoken_end_s"]) for s in status["segments"]
            ] or ([(0.0, duration)] if narration else [])
            for a, b in spans:
                duck[round(a * RATE) : round(b * RATE)] = 0.45
            duck = np.convolve(duck, np.ones(2400) / 2400, mode="same").astype(np.float32)
            bed[: len(bed_music)] += bed_music[: len(bed)] * duck[: len(bed_music)]
            if status["mode"] == "silence":
                status["mode"] = "music"
        peak = float(np.max(np.abs(bed)))
        if peak > 0.94:
            bed *= 0.94 / peak
        dest = directory / "soundtrack.wav"
        _save(dest, bed)
        os.replace(dest, output)
    return status
