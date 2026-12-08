"""Command line: ingest videos, search them, ask questions.

  python -m vqa.cli ingest data/videos/tears_of_steel.mov
  python -m vqa.cli search tears_of_steel "a robot hand"
  python -m vqa.cli ask tears_of_steel "Why does Celia break up with Thom?"
"""
import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(prog="vqa")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("ingest", help="index a video file")
    a.add_argument("video", type=Path)
    a.add_argument("--id")
    a.add_argument("--no-asr", action="store_true")

    e = sub.add_parser("embed", help="add embeddings from another CLIP model to an indexed video")
    e.add_argument("video_id")
    e.add_argument("--clip", required=True)

    r = sub.add_parser("asr", help="redo the transcript of an indexed video")
    r.add_argument("video_id")
    r.add_argument("--model")

    s = sub.add_parser("search", help="search an indexed video")
    s.add_argument("video_id")
    s.add_argument("query")
    s.add_argument("--mode", default="hybrid", choices=["visual", "speech", "hybrid"])
    s.add_argument("-k", type=int, default=5)

    q = sub.add_parser("ask", help="answer a question with the agent (or --baseline)")
    q.add_argument("video_id")
    q.add_argument("question")
    q.add_argument("--baseline", action="store_true")

    args = p.parse_args()
    if args.cmd == "ingest":
        from .ingest import ingest
        print(ingest(args.video, args.id, with_asr=not args.no_asr))
    elif args.cmd == "embed":
        from .ingest import embed_existing
        print(embed_existing(args.video_id, args.clip))
    elif args.cmd == "asr":
        from .ingest import transcribe_existing
        print(transcribe_existing(args.video_id, *([args.model] if args.model else [])))
    elif args.cmd == "search":
        from .search import VideoIndex
        for h in VideoIndex(args.video_id).search(args.query, args.mode, args.k):
            print(f"{h.start:7.1f}-{h.end:7.1f}  {h.score:.3f}  {','.join(h.sources):13s} {h.transcript[:80]}")
    elif args.cmd == "ask":
        from .agent import run_agent, run_baseline
        from .search import VideoIndex
        index = VideoIndex(args.video_id)
        result = (run_baseline if args.baseline else run_agent)(index, args.question)
        print(json.dumps(result.to_dict(), indent=1))


if __name__ == "__main__":
    main()
