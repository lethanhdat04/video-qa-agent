"""Compare Whisper variants on Tears of Steel: WER against the official subtitles, CPU time,
and how tight the segment times are (long segments make speech search point at the wrong moment).

  python -m eval.asr_compare --models small.en medium.en large-v3-turbo
"""
import argparse
import json
import time

import numpy as np

from eval.asr_wer import SRT, srt_text, wer, words
from vqa import config
from vqa.ingest import load_audio, transcribe


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["small.en", "medium.en", "large-v3-turbo"])
    p.add_argument("--vad", choices=["on", "off", "both"], default="both")
    args = p.parse_args()

    audio = load_audio(config.VIDEO_DIR / "tears_of_steel.mov")
    ref = words(srt_text(SRT))
    out = config.RESULTS_DIR / "asr_compare.json"
    # results accumulate across runs: one process per model keeps CPU memory in check
    rows = json.loads(out.read_text()) if out.exists() else []
    vads = {"on": [True], "off": [False], "both": [True, False]}[args.vad]
    for model in args.models:
        for vad in vads:
            rows = [r for r in rows if (r["model"], r["vad"]) != (model, vad)]
            t0 = time.perf_counter()
            segs = transcribe(None, model, vad=vad, audio=audio)
            secs = time.perf_counter() - t0
            lengths = np.array([s["end"] - s["start"] for s in segs])
            hyp = words(" ".join(s["text"] for s in segs))
            row = {"model": model, "vad": vad, "wer": round(100 * wer(ref, hyp), 1),
                   "cpu_s": round(secs, 1), "segments": len(segs),
                   "segments_over_10s": int((lengths > 10).sum()), "median_len_s": round(float(np.median(lengths)), 1)}
            rows.append(row)
            print(row, flush=True)
            out.parent.mkdir(exist_ok=True)
            out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
