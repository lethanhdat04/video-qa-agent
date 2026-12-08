"""Word error rate of the Whisper transcript against the official Tears of Steel English subtitles.

  python -m eval.asr_wer
"""
import json
import re

from vqa import config

SRT = config.VIDEO_DIR / "tears_of_steel.srt"


def words(text: str) -> list[str]:
    text = re.sub(r"\[[^\]]*\]|<[^>]*>", " ", text.lower())
    return re.findall(r"[a-z0-9']+", text.replace("-", " "))


def srt_text(path) -> str:
    keep = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.isdigit() or "-->" in line:
            continue
        keep.append(line)
    return " ".join(keep)


def wer(ref: list[str], hyp: list[str]) -> float:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / len(ref)


def main() -> None:
    meta = json.loads((config.INDEX_DIR / "tears_of_steel" / "meta.json").read_text(encoding="utf-8"))
    ref = words(srt_text(SRT))
    hyp = words(" ".join(t["text"] for t in meta["transcript"]))
    row = {"model": meta.get("asr_model", "small.en"), "ref_words": len(ref), "hyp_words": len(hyp),
           "wer": round(100 * wer(ref, hyp), 1), "asr_seconds": meta["timings"].get("asr_s"),
           "video_seconds": meta["duration"]}
    print(row)
    out = config.RESULTS_DIR / "asr_wer.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(row, indent=1))


if __name__ == "__main__":
    main()
