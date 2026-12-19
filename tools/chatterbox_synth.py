#!/usr/bin/env python3
"""Chatterbox Multilingual V3 (CPU) benchmark + long Egyptian sample.

Runs on a GitHub Actions runner. Measures:
  - model load time
  - per-sentence synthesis time and total synthesis time
  - peak RSS of the whole process (ru_maxrss)
  - audio duration, and loudness after a -16 LUFS normalisation pass

Writes samples/chatterbox-long.mp3, samples/chatterbox-long.wav and
samples/bench.json so the numbers and the audio can be pulled without the log.
"""
import json
import os
import platform
import resource
import subprocess
import sys
import time

OUT = "samples"
os.makedirs(OUT, exist_ok=True)

# Long Egyptian script: names, numbers, dates, percentages, prices, a question,
# an exclamation, soft pauses, and the everyday words he asked for.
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

SILENCE_MS = 350  # short breathing gap between sentences


def peak_rss_mb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def run(cmd):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if p.returncode != 0:
        print(p.stdout[-2000:], file=sys.stderr)
        print(p.stderr[-2000:], file=sys.stderr)
    return p.returncode, p.stdout, p.stderr


def ffprobe_duration(path):
    _, out, _ = run(f'ffprobe -v error -show_entries format=duration -of default=nw=1:nk=1 "{path}"')
    try:
        return round(float(out.strip()), 2)
    except Exception:
        return None


def loudness(path):
    _, out, err = run(f'ffmpeg -hide_banner -nostats -i "{path}" -af loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json -f null -')
    blob = err[err.rfind("{"):] if "{" in err else ""
    try:
        j = json.loads(blob)
        return {
            "input_i": j.get("input_i"),
            "input_tp": j.get("input_tp"),
            "output_i": j.get("output_i"),
            "output_tp": j.get("output_tp"),
        }
    except Exception:
        return {}


def main():
    info = {
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    info["mem_total_mb"] = int(line.split()[1]) // 1024
    except Exception:
        pass
    _, out, _ = run("nproc")
    info["nproc"] = out.strip()

    t0 = time.time()
    import torch
    info["torch"] = torch.__version__
    print("torch", torch.__version__, "threads", torch.get_num_threads())

    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    import torchaudio

    t_load0 = time.time()
    model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
    info["load_s"] = round(time.time() - t_load0, 1)
    info["load_peak_rss_mb"] = peak_rss_mb()
    info["sr"] = model.sr
    print(f"model loaded in {info['load_s']}s, peak rss {info['load_peak_rss_mb']} MB")

    import numpy as np

    chunks = []
    per_sentence = []
    gap = np.zeros(int(model.sr * SILENCE_MS / 1000.0), dtype=np.float32)
    t_gen0 = time.time()
    for i, s in enumerate(SENTENCES):
        st = time.time()
        try:
            wav = model.generate(s, language_id="ar")
            if hasattr(wav, "detach"):
                wav = wav.detach().cpu().numpy()
            wav = np.squeeze(np.asarray(wav, dtype=np.float32))
            dur = len(wav) / float(model.sr)
            per_sentence.append({"i": i, "chars": len(s), "gen_s": round(time.time() - st, 2), "audio_s": round(dur, 2)})
            chunks.append(wav)
            chunks.append(gap)
            print(f"[{i + 1}/{len(SENTENCES)}] {time.time() - st:.1f}s -> {dur:.2f}s audio")
        except Exception as e:  # keep going, report the failure
            per_sentence.append({"i": i, "chars": len(s), "error": f"{type(e).__name__}: {str(e)[:200]}"})
            print(f"[{i + 1}] FAILED {type(e).__name__}: {e}")
    info["gen_total_s"] = round(time.time() - t_gen0, 1)
    info["per_sentence"] = per_sentence
    info["gen_peak_rss_mb"] = peak_rss_mb()
    info["total_wall_s"] = round(time.time() - t0, 1)

    if not chunks:
        info["error"] = "no audio generated"
        json.dump(info, open(f"{OUT}/bench.json", "w"), ensure_ascii=False, indent=2)
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 1

    audio = np.concatenate(chunks)
    info["audio_s"] = round(len(audio) / float(model.sr), 2)
    raw = f"{OUT}/chatterbox-long-raw.wav"
    torchaudio.save(raw, torch.from_numpy(audio).unsqueeze(0), model.sr)
    info["raw_loudness"] = loudness(raw)

    # -16 LUFS, true peak -1.5 dB, then a 44.1 kHz mp3 for review
    mp3 = f"{OUT}/chatterbox-long.mp3"
    run(f'ffmpeg -y -hide_banner -loglevel error -i "{raw}" -af loudnorm=I=-16:TP=-1.5:LRA=11 -ar 44100 "{mp3}"')
    info["mp3_s"] = ffprobe_duration(mp3)
    info["mp3_loudness"] = loudness(mp3)
    info["mp3_bytes"] = os.path.getsize(mp3) if os.path.exists(mp3) else None
    info["final_peak_rss_mb"] = peak_rss_mb()
    info["rtf"] = round(info["gen_total_s"] / info["audio_s"], 2) if info.get("audio_s") else None

    json.dump(info, open(f"{OUT}/bench.json", "w"), ensure_ascii=False, indent=2)
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
