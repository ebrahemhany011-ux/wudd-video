#!/usr/bin/env python3
"""Chatterbox Multilingual V3 (CPU) - v4: slower, cleaner, two variants.

Base is the per-sentence variant (B). One generation pass feeds two builds:
  B1  longer pauses only (480 ms between sentences, 750 ms between scenes)
  B2  same pauses + each sentence at atempo 0.95 (pitch kept, no resample)

Per segment: trim silence -> (B2: atempo) -> 20 ms fade -> gain to -18 dBFS RMS.
Then one global two-pass -16 LUFS normalisation of the whole track.

Writes samples/chatterbox-b1.mp3, samples/chatterbox-b2.mp3, samples/bench-v4.json.
"""
import json
import os
import platform
import re
import resource
import subprocess
import sys
import time

import numpy as np

OUT = "samples"
os.makedirs(OUT, exist_ok=True)

SR_TARGET = 24000
GAP_SENTENCE_MS = 480
GAP_SCENE_MS = 750
FADE_MS = 20
TRIM_DB = -45.0
PAD_MS = 40
SEED = 1234
TARGET_RMS_DB = -18.0
ATEMPO = 0.95

SENTENCES = [
    "أهلاً بيك، أنا وِدّ، المساعد الذكي بتاعك.",
    "النهاردة هنتكلم عن حاجة بسيطة بس مهمة: إزاي تخلّي شغلك اليومي أسرع من غير ما تتعب.",
    "فاكر آخر مرة قلت لنفسك: هعمل ده بكرة؟ عشان كده أنا موجود.",
    "دلوقتي، خلّينا نشوف الأرقام: الشهر اللي فات، سبعة وأربعين عميل جرّبوا Wudd AI، ونسبة الرضا وصلت إثنين وتسعين بالمية، ومتوسط الرد بقى تلات فاصلة أربعة ثانية بس.",
    "والسعر؟ الخطة الأساسية بتبدأ من مية تسعة وتسعين جنيه في الشهر، والاحترافية أربعة مية تسعة وتسعين جنيه، وفيه خصم خمسة وعشرين بالمية لو دفعت سنوي قبل خمستاشر مارس ألفين وسبعة وعشرين.",
    "أنا مش بقولك كده وخلاص، أنا بشتغل معاك خطوة بخطوة، وكل حاجة بتتحفظ في مكان آمن.",
    "Code Seil هي الشركة اللي بتبني الحلول دي، وإبراهيم هاني هو اللي بدأ المشروع ده من الصفر.",
    "تحب نبدأ النهاردة؟ قولّي عايز إيه، وأنا هجهزه لك. تمام كده؟",
    "لسه فيه حاجة ناقصة؟ مش مشكلة، هيبقى فيه تحديث قريب، والفريق لسه بيطوّر.",
    "شكراً ليك، ونشوفك على خير.",
]
SCENE_ENDS = {3, 5, 8, 10}  # a scene ends after these sentence counts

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
    blocks = re.findall(r"\{[^{}]*\}", err)
    if not blocks:
        return {}
    try:
        j = json.loads(blocks[-1])
    except Exception:
        return {}
    return {k: j.get(k) for k in ("input_i", "input_tp", "input_lra", "input_thresh")}


def loudnorm_two_pass(src, dst, bitrate="192k"):
    m = loudnorm_measure(src)
    if not m.get("input_i"):
        return False, {}
    af = (
        f'loudnorm=I=-16:TP=-1.5:LRA=11:measured_I={m["input_i"]}:measured_TP={m["input_tp"]}'
        f':measured_LRA={m["input_lra"]}:measured_thresh={m["input_thresh"]}:linear=true'
    )
    rc, _, _ = sh(f'ffmpeg -y -hide_banner -loglevel error -i "{src}" -af {af} -ar 44100 -b:a {bitrate} "{dst}"')
    return rc == 0 and os.path.exists(dst), m


def rms_db(x):
    if x.size == 0:
        return None
    r = float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))
    return round(20 * np.log10(max(r, 1e-9)), 2)


def trim(x, sr):
    if x.size == 0:
        return x
    thresh = 10 ** (TRIM_DB / 20.0) * max(1e-9, float(np.max(np.abs(x))))
    idx = np.where(np.abs(x) > thresh)[0]
    if idx.size == 0:
        return x
    pad = int(sr * PAD_MS / 1000.0)
    return x[max(0, int(idx[0]) - pad): min(x.size, int(idx[-1]) + pad)]


def fade(x, sr):
    n = int(sr * FADE_MS / 1000.0)
    if x.size < 2 * n or n == 0:
        return x
    y = x.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    y[:n] *= ramp
    y[-n:] *= ramp[::-1]
    return y


def gain_to(x, target_db=TARGET_RMS_DB):
    cur = rms_db(x)
    if cur is None or cur <= -90:
        return x
    return (x * (10 ** ((target_db - cur) / 20.0))).astype(np.float32)


def atempo(x, sr, factor):
    """ffmpeg atempo keeps pitch. No resampling: the rate stays 24 kHz."""
    tmp_in, tmp_out = "samples/_a_in.wav", "samples/_a_out.wav"
    import torch
    import torchaudio
    torchaudio.save(tmp_in, torch.from_numpy(x).unsqueeze(0), sr)
    rc, _, err = sh(f'ffmpeg -y -hide_banner -loglevel error -i {tmp_in} -filter:a atempo={factor} -ar {sr} {tmp_out}')
    if rc != 0:
        raise RuntimeError("atempo failed: " + err[-200:])
    y, sr2 = torchaudio.load(tmp_out)
    os.remove(tmp_in)
    os.remove(tmp_out)
    return np.squeeze(y.numpy()).astype(np.float32), sr2


def build(segments, scene_ends, name, sr=SR_TARGET):
    parts, starts = [], []
    for i, s in enumerate(segments):
        if i:
            gap_ms = GAP_SCENE_MS if i in scene_ends else GAP_SENTENCE_MS
            parts.append(np.zeros(int(sr * gap_ms / 1000.0), dtype=np.float32))
        starts.append(sum(p.size for p in parts))
        parts.append(s)
    audio = np.clip(np.concatenate(parts), -1.0, 1.0)

    win = int(sr * 0.3)
    joins = []
    for i in range(1, len(segments)):
        before = segments[i - 1][-win:]
        after = segments[i][:win]
        rb, ra = rms_db(before), rms_db(after)
        joins.append({"at_s": round(starts[i] / sr, 2), "before_db": rb, "after_db": ra,
                      "delta_db": None if (rb is None or ra is None) else round(abs(ra - rb), 2)})

    import torch
    import torchaudio
    wav = f"{OUT}/chatterbox-{name}.wav"
    torchaudio.save(wav, torch.from_numpy(audio).unsqueeze(0), sr)
    mp3 = f"{OUT}/chatterbox-{name}.mp3"
    ok, measured = loudnorm_two_pass(wav, mp3)
    return {
        "name": name,
        "audio_s": round(audio.size / float(sr), 3),
        "joins": joins,
        "loudness_before": measured,
        "normalised": ok,
        "mp3_s": ffprobe_duration(mp3) if ok else None,
        "loudness_after": loudnorm_measure(mp3) if ok else {},
        "mp3_bytes": os.path.getsize(mp3) if os.path.exists(mp3) else None,
    }


def main():
    info = {
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "settings": dict(GEN_KW),
        "gap_sentence_ms": GAP_SENTENCE_MS,
        "gap_scene_ms": GAP_SCENE_MS,
        "fade_ms": FADE_MS,
        "trim_db": TRIM_DB,
        "target_rms_db": TARGET_RMS_DB,
        "atempo": ATEMPO,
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
    print(f"model loaded in {info['load_s']}s threads={info['threads']}")

    sr = model.sr
    raw_segments, rows = [], []
    t_gen = time.time()
    for i, s in enumerate(SENTENCES):
        st = time.time()
        wav = model.generate(s, **GEN_KW)
        if hasattr(wav, "detach"):
            wav = wav.detach().cpu().numpy()
        x = np.squeeze(np.asarray(wav, dtype=np.float32))
        raw_s = len(x) / float(sr)
        x = x - float(np.mean(x))
        x = trim(x, sr)
        rows.append({"i": i, "chars": len(s), "gen_s": round(time.time() - st, 1),
                     "raw_s": round(raw_s, 2), "trimmed_ms": round((raw_s - len(x) / float(sr)) * 1000)})
        raw_segments.append(x)
        print(f"[{i + 1}/{len(SENTENCES)}] {time.time() - st:.1f}s raw={raw_s:.2f} kept={len(x) / float(sr):.2f}")
    info["gen_total_s"] = round(time.time() - t_gen, 1)
    info["gen_peak_rss_mb"] = peak_rss_mb()
    info["segments"] = rows

    # ---------- B1: longer pauses only ----------
    t_b1 = time.time()
    seg_b1 = [fade(gain_to(s), sr) for s in raw_segments]
    info["B1_build_s"] = round(time.time() - t_b1, 1)
    info["B1"] = build(seg_b1, SCENE_ENDS, "b1")

    # ---------- B2: longer pauses + atempo 0.95 ----------
    t_b2 = time.time()
    seg_b2, slowed = [], []
    for i, s in enumerate(raw_segments):
        y, sr2 = atempo(s, sr, ATEMPO)
        slowed.append({"i": i, "before_s": round(len(s) / float(sr), 2), "after_s": round(len(y) / float(sr2), 2)})
        seg_b2.append(fade(gain_to(y), sr2))
    info["B2_build_s"] = round(time.time() - t_b2, 1)
    info["B2_segments"] = slowed
    info["B2"] = build(seg_b2, SCENE_ENDS, "b2", sr=sr2)

    info["total_wall_s"] = round(time.time() - t0, 1)
    info["peak_rss_mb"] = peak_rss_mb()
    info["rtf_gen"] = round(info["gen_total_s"] / info["B1"]["audio_s"], 2) if info["B1"]["audio_s"] else None

    json.dump(info, open(f"{OUT}/bench-v4.json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
