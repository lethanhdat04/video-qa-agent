"""Merge the per-video annotation files into eval/data/queries.jsonl and eval/data/qa.jsonl.

Answer options are shuffled with a fixed seed so the correct letter is spread over A-D
(the annotations list the correct option wherever it was written).

  python -m eval.build_sets
"""
import json
import random

from vqa import config

DATA = config.ROOT / "eval" / "data"
VIDEOS = ["tos", "ed", "bbb"]


def read(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write(path, rows) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def main() -> None:
    rng = random.Random(7)
    queries, qa = [], []
    for v in VIDEOS:
        queries += read(DATA / f"queries_{v}.jsonl")
        for q in read(DATA / f"qa_{v}.jsonl"):
            correct = q["options"]["ABCD".index(q["answer"])]
            options = q["options"][:]
            rng.shuffle(options)
            qa.append({**q, "options": options, "answer": "ABCD"[options.index(correct)]})
    write(DATA / "queries.jsonl", queries)
    write(DATA / "qa.jsonl", qa)
    letters = {k: sum(q["answer"] == k for q in qa) for k in "ABCD"}
    print(f"{len(queries)} queries, {len(qa)} questions, answer letters {letters}")


if __name__ == "__main__":
    main()
