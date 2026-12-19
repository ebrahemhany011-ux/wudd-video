#!/usr/bin/env python3
"""Chatterbox Multilingual V3 (CPU) - v2: clean joins between segments.

Changes over v1 (v1 produced audible jumps at the joins):
  1. each scene is synthesised as one block (not sentence by sentence)
  2. leading/trailing silence trimmed per block, then a controlled 200 ms gap
  3. 20 ms fade in / fade out per block (kills the clicks)
  4. one global -16 LUFS normalisation at the end, never per segment
  5. identical sampling settings for every block + one fixed seed
  6. DC offset removed, everything resampled to one rate

Writes samples/chatterbox-long-fixed.wav/.mp3 and samples/bench-fixed.json.
"""
import json
import os
import platform
import resource
import subprocess
import sys
import time

import numpy as np

OUT = "samples"
os.makedirs(OUT, exist_ok=True)

SR_TARGET = 24000
GAP_MS = 200
FADE_MS = 20
TRIM_DB = -45.0
PAD_MS = 40
SEED = 1234

# Same 10 sentences as the sample he heard, grouped into 4 scenes.
SCENES = [
    [
        "أهلاً بيك، أنا وِدّ، المساعد الذكي بتاعك.",
        "النهاردة هنتكلم عن حاجة بسيطة بس مهمة: إزاي تخلّي شغلك اليومي أسرع من غير ما تتعب.",
        "فاكر آخر مرة قلت لنفسك: هعمل ده بكرة؟ عشان كده أنا موجود.",
    ],
    [
        "دلوقتي، خلّينا نشوف الأرقام: الشهر اللي فات، سبعة وأربعين عميل جرّبوا Wudd AI، ونسبة الرضا وصلت إثنين وتسعين بالمية، ومتوسط الرد بقى تلات فاصلة أربعة ثانية بس.",
        "والسعر؟ الخطة الأساسية بتبدأ من مية تسعة وتسعين جنيه في الشهر، والاحترافية أربعة مية تسعة وتسعين جنيه، وفيه خصم خمسة وعشرين بالمية لو دفعت سنوي قبل خمستاشر مارس ألفين وسبعة وعشرين.",
    ],
    [
        "أنا مش بقولك كده وخلاص، أنا بشتغل معاك خطوة بخطوة، وكل حاجة بتتحفظ في مكان آمن.",
        "Code Seil هي الشركة اللي بتبني الحلول دي، وإبراهيم هاني هو اللي بدأ المشروع ده من الصفر.",
        "تحب نبدأ النهاردة؟ قولّي عايز إيه، وأنا هجهزه لك. تمام كده؟",
    ],
    [
        "لسه فيه حاجة ناقصة؟ مش مشكلة، هيبقى فيه تحديث قريب، والفريق لسه بيطوّر.",
        "شكراً ليك، ونشوفك على خير.",
    ],
]

# identical generation settings for every block (his point 5)
GEN_KW = dict(
    language_id="ar",
    exaggeration=0.5,
    cfg_weight=0.5,
    temperature=0.8,
    repetition_penalty=2.0,
    min_p=0.05,
    top_p=1.0,
)


def peak_rss_mb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def sh(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def ffprobe_duration(path):
    _, out, _ = sh(f'ffprobe -v error -show_entries format=duration -of default=nw=1:nk=1 "{path}"')
    try:
        return round(float(out.strip()), 3)
    except Exception:
        return None


def loudnorm_measure(path):
    _, _, err = sh(f'ffmpeg -hide_banner -nostats -i "{path}" -af loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json -f null -')
    blob = err[err.rfind("{"):] if "{" in err else ""
    try:
        j = json.loads(blob)
        return {k: j.get(k) for k in ("input_i", "input_tp", "input_lra", "input_thresh")}
    except Exception:
        return {}


def loudnorm_two_pass(src, dst, bitrate=None):
    """Measure once, then normalise linearly with the measured values (no pumping)."""
    m = loudnorm_measure(src)
    if not m.get("input_i"):
        return False, {}
    af = (
        f'loudnorm=I=-16:TP=-1.5:LRA=11:measured_I={m["input_i"]}:measured_TP={m["input_tp"]}'
        f':measured_LRA={m["input_lra"]}:measured_thresh={m["input_thresh"]}:linear=true:print_format=json'
    )
    extra = f"-ar 44100 -b:a {bitrate}" if bitrate else ""
    rc, _, _ = sh(f'ffmpeg -y -hide_banner -loglevel error -i "{src}" -af {af} {extra} "{dst}"')
    return rc == 0, m


def trim(x, sr):
    """Cut leading/trailing silence, keep a small pad so the first/last phoneme survives."""
    if x.size == 0:
        return x
    thresh = 10 ** (TRIM_DB / 20.0) * max(1e-9, float(np.max(np.abs(x))))
    idx = np.where(np.abs(x) > thresh)[0]
    if idx.size == 0:
        return x
    pad = int(sr * PAD_MS / 1000.0)
    a = max(0, int(idx[0]) - pad)
    b = min(x.size, int(idx[-1]) + pad)
    return x[a:b]


def fade(x, sr):
    n = int(sr * FADE_MS / 1000.0)
    if x.size < 2 * n or n == 0:
        return x
    y = x.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y


def rms_db(x):
    if x.size == 0:
        return None
    r = float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))
    return round(20 * np.log10(max(r, 1e-9)), 2)


def main():
    info = {
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "settings": {k: v for k, v in GEN_KW.items()},
        "gap_ms": GAP_MS,
        "fade_ms": FADE_MS,
        "trim_db": TRIM_DB,
        "seed": SEED,
    }
    t0 = time.time()

    import torch
    import torchaudio
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    info["torch"] = torch.__version__
    info["threads"] = torch.get_num_threads()

    t_load = time.time()
    model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
    info["load_s"] = round(time.time() - t_load, 1)
    info["load_peak_rss_mb"] = peak_rss_mb()
    info["sr"] = model.sr
    print(f"model loaded in {info['load_s']}s, sr={model.sr}, threads={info['threads']}")

    sr = model.sr
    blocks = []
    per_scene = []
    t_gen = time.time()
    for i, sentences in enumerate(SCENES):
        text = " ".join(sentences)
        st = time.time()
        wav = model.generate(text, **GEN_KW)
        if hasattr(wav, "detach"):
            wav = wav.detach().cpu().numpy()
        x = np.squeeze(np.asarray(wav, dtype=np.float32))
        raw_s = len(x) / float(sr)
        if sr != SR_TARGET:  # keep one sample rate for every block
            x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR_TARGET).numpy()
        x = x - float(np.mean(x))            # DC offset
        x = trim(x, SR_TARGET)
        x = fade(x, SR_TARGET)
        trimmed_s = len(x) / float(SR_TARGET)
        per_scene.append({
            "scene": i,
            "chars": len(text),
            "gen_s": round(time.time() - st, 1),
            "audio_raw_s": round(raw_s, 2),
            "audio_trimmed_s": round(trimmed_s, 2),
            "trimmed_ms": round((raw_s - trimmed_s) * 1000),
            "rms_db": rms_db(x),
        })
        blocks.append(x)
        print(f"[scene {i + 1}/{len(SCENES)}] {time.time() - st:.1f}s raw={raw_s:.2f}s trimmed={trimmed_s:.2f}s rms={rms_db(x)}dB")
    info["gen_total_s"] = round(time.time() - t_gen, 1)
    info["per_scene"] = per_scene
    info["gen_peak_rss_mb"] = peak_rss_mb()

    gap = np.zeros(int(SR_TARGET * GAP_MS / 1000.0), dtype=np.float32)
    parts = []
    bounds = []
    for i, b in enumerate(blocks):
        if i:
            parts.append(gap)
        bounds.append(sum(p.size for p in parts))
        parts.append(b)
    audio = np.concatenate(parts)
    audio = np.clip(audio, -1.0, 1.0)

    # jump check at every join: RMS of the 100 ms before vs 100 ms after
    win = int(SR_TARGET * 0.1)
    jumps = []
    for b in bounds[1:]:
        before = audio[max(0, b - win - int(SR_TARGET * GAP_MS / 1000.0)): b - int(SR_TARGET * GAP_MS / 1000.0)]
        after = audio[b: b + win]
        rb, ra = rms_db(before), rms_db(after)
        jumps.append({"at_s": round(b / SR_TARGET, 2), "before_db": rb, "after_db": ra,
                      "jump_db": None if (rb is None or ra is None) else round(abs(ra - rb), 2)})
    info["joins"] = jumps
    info["audio_s"] = round(audio.size / float(SR_TARGET), 3)
    info["total_wall_s"] = round(time.time() - t0, 1)
    info["rtf"] = round(info["gen_total_s"] / info["audio_s"], 2) if info["audio_s"] else None

    raw_path = f"{OUT}/chatterbox-long-fixed.wav"
    torchaudio.save(raw_path, torch.from_numpy(audio).unsqueeze(0), SR_TARGET)
    info["raw_loudness"] = loudnorm_measure(raw_path)

    mp3 = f"{OUT}/chatterbox-long-fixed.mp3"
    ok, measured = loudnorm_two_pass(raw_path, mp3, bitrate="192k")
    info["normalised"] = ok
    info["mp3_s"] = ffprobe_duration(mp3)
    info["mp3_loudness"] = loudnorm_measure(mp3)
    info["mp3_bytes"] = os.path.getsize(mp3) if os.path.exists(mp3) else None
    info["final_peak_rss_mb"] = peak_rss_mb()

    json.dump(info, open(f"{OUT}/bench-fixed.json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
