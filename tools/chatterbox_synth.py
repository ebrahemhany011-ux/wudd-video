#!/usr/bin/env python3
"""Chatterbox Multilingual V3 (CPU) - v3: clean joins, two variants, one run.

Fixes over v1 (v1 had audible jumps at the joins):
  - leading/trailing silence trimmed per segment, then a controlled 200 ms gap
  - 20 ms fade in / fade out per segment (kills the clicks)
  - every segment gain-matched to one RMS target, then ONE global -16 LUFS pass
  - identical sampling settings and one fixed seed for every call
  - DC offset removed, one sample rate throughout

Two variants are produced from the same text so they can be compared by ear:
  B  sentences_clean : one call per sentence (content-safe), trimmed joins
  C  scenes_clean    : one call per scene block (fewer joins, faster speech)

Writes samples/*.wav/.mp3 and samples/bench-v3.json.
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
GAP_MS = 200
FADE_MS = 20
TRIM_DB = -45.0
PAD_MS = 40
SEED = 1234
TARGET_RMS_DB = -18.0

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

SCENE_SPLIT = [3, 5, 8, 10]  # sentence counts per scene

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
    """ffmpeg prints the loudnorm JSON to stderr; take the last {...} block only."""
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


def clean_segment(x, sr):
    x = np.squeeze(np.asarray(x, dtype=np.float32))
    if sr != SR_TARGET:
        import torch
        import torchaudio
        x = torchaudio.functional.resample(torch.from_numpy(x), sr, SR_TARGET).numpy()
    x = x - float(np.mean(x))
    return fade(trim(x, SR_TARGET), SR_TARGET)


def build(segments, name):
    gap = np.zeros(int(SR_TARGET * GAP_MS / 1000.0), dtype=np.float32)
    parts, starts = [], []
    for i, s in enumerate(segments):
        if i:
            parts.append(gap)
        starts.append(sum(p.size for p in parts))
        parts.append(s)
    audio = np.clip(np.concatenate(parts), -1.0, 1.0)

    # join check: last 300 ms of speech before the gap vs first 300 ms after it
    win = int(SR_TARGET * 0.3)
    glen = gap.size
    joins = []
    for b in starts[1:]:
        before = audio[max(0, b - glen - win): max(0, b - glen)]
        after = audio[b: b + win]
        rb, ra = rms_db(before), rms_db(after)
        joins.append({
            "at_s": round(b / SR_TARGET, 2),
            "before_db": rb,
            "after_db": ra,
            "delta_db": None if (rb is None or ra is None) else round(abs(ra - rb), 2),
        })

    wav = f"{OUT}/chatterbox-{name}.wav"
    import torch
    import torchaudio
    torchaudio.save(wav, torch.from_numpy(audio).unsqueeze(0), SR_TARGET)
    mp3 = f"{OUT}/chatterbox-{name}.mp3"
    ok, measured = loudnorm_two_pass(wav, mp3)
    return {
        "name": name,
        "segments": len(segments),
        "audio_s": round(audio.size / float(SR_TARGET), 3),
        "joins": joins,
        "join_delta_db_max": max([j["delta_db"] for j in joins if j["delta_db"] is not None] or [0]),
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
        "gap_ms": GAP_MS,
        "fade_ms": FADE_MS,
        "trim_db": TRIM_DB,
        "target_rms_db": TARGET_RMS_DB,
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

    def synth(text):
        wav = model.generate(text, **GEN_KW)
        if hasattr(wav, "detach"):
            wav = wav.detach().cpu().numpy()
        return np.squeeze(np.asarray(wav, dtype=np.float32))

    # ---------- variant B: one call per sentence ----------
    t_b = time.time()
    seg_b, rows_b = [], []
    for i, s in enumerate(SENTENCES):
        st = time.time()
        x = synth(s)
        raw = len(x) / float(model.sr)
        y = gain_to(clean_segment(x, model.sr))
        seg_b.append(y)
        rows_b.append({"i": i, "chars": len(s), "gen_s": round(time.time() - st, 1),
                       "raw_s": round(raw, 2), "kept_s": round(len(y) / SR_TARGET, 2),
                       "trimmed_ms": round((raw - len(y) / SR_TARGET) * 1000), "rms_db": rms_db(y)})
        print(f"B[{i + 1}/{len(SENTENCES)}] {time.time() - st:.1f}s raw={raw:.2f} kept={len(y) / SR_TARGET:.2f}")
    info["B_gen_s"] = round(time.time() - t_b, 1)
    info["B_segments"] = rows_b
    info["B"] = build(seg_b, "sentences-clean")

    # ---------- variant C: one call per scene block ----------
    t_c = time.time()
    seg_c, rows_c, pos = [], [], 0
    for si, n in enumerate(SCENE_SPLIT):
        text = " ".join(SENTENCES[pos:pos + n])
        pos += n
        st = time.time()
        x = synth(text)
        raw = len(x) / float(model.sr)
        y = gain_to(clean_segment(x, model.sr))
        seg_c.append(y)
        rows_c.append({"scene": si, "chars": len(text), "gen_s": round(time.time() - st, 1),
                       "raw_s": round(raw, 2), "kept_s": round(len(y) / SR_TARGET, 2),
                       "trimmed_ms": round((raw - len(y) / SR_TARGET) * 1000), "rms_db": rms_db(y)})
        print(f"C[{si + 1}/{len(SCENE_SPLIT)}] {time.time() - st:.1f}s raw={raw:.2f} kept={len(y) / SR_TARGET:.2f}")
    info["C_gen_s"] = round(time.time() - t_c, 1)
    info["C_segments"] = rows_c
    info["C"] = build(seg_c, "scenes-clean")

    info["total_wall_s"] = round(time.time() - t0, 1)
    info["gen_total_s"] = round(info["B_gen_s"] + info["C_gen_s"], 1)
    info["peak_rss_mb"] = peak_rss_mb()
    info["rtf_B"] = round(info["B_gen_s"] / info["B"]["audio_s"], 2) if info["B"]["audio_s"] else None
    info["rtf_C"] = round(info["C_gen_s"] / info["C"]["audio_s"], 2) if info["C"]["audio_s"] else None

    json.dump(info, open(f"{OUT}/bench-v3.json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
