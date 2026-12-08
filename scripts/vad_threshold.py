"""One-off check: does a lower VAD threshold recover the subtitle lines that VAD dropped
(battle scenes with loud music) without hurting WER?"""
import json
import sys

from faster_whisper import WhisperModel

from eval.asr_wer import SRT, srt_text, wer, words
from vqa import config
from vqa.ingest import load_audio

MISSING = ["quiet on set", "abort", "overwrite complete", "world's changed", "lesson"]

audio = load_audio(config.VIDEO_DIR / "tears_of_steel.mov")
ref = words(srt_text(SRT))
model = WhisperModel("large-v3-turbo", device="cpu", compute_type="int8")
rows = []
for threshold in map(float, sys.argv[1:]):
    segs, _ = model.transcribe(audio, language="en", vad_filter=True, beam_size=5,
                               vad_parameters={"threshold": threshold})
    text = " ".join(s.text for s in segs)
    found = [m for m in MISSING if m in text.lower().replace("’", "'")]
    rows.append({"vad_threshold": threshold, "wer": round(100 * wer(ref, words(text)), 1),
                 "recovered": f"{len(found)}/{len(MISSING)}", "lines": found})
    print(rows[-1], flush=True)
(config.RESULTS_DIR / "vad_threshold.json").write_text(json.dumps(rows, indent=1))
