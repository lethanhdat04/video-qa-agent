"""Multiple-choice video QA: agent vs. single-step RAG baseline (eval/data/qa.jsonl).

Each record is stored in results/qa_runs.jsonl as soon as it finishes, so a run that is
interrupted (rate limit, network) resumes where it stopped and never pays twice.

  python -m eval.qa --systems baseline agent
  python -m eval.qa --report
"""
import argparse
import json
import time
from collections import defaultdict

import numpy as np

from vqa import config
from vqa.agent import overlaps, run_agent, run_baseline, run_blind
from vqa.llm import Claude
from vqa.search import VideoIndex

QA = config.ROOT / "eval" / "data" / "qa.jsonl"
RUNS = config.RESULTS_DIR / "qa_runs.jsonl"
SYSTEMS = {"agent": run_agent, "baseline": run_baseline, "blind": run_blind}


def load_jsonl(path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prompt(q: dict) -> str:
    options = "\n".join(f"{k}) {v}" for k, v in zip("ABCD", q["options"], strict=True))
    return f"{q['question']}\n{options}\nAnswer with the letter of the correct option."


def localized(evidence: list[dict], spans: list[list[float]]) -> bool:
    """Did any cited evidence span overlap the ground-truth moment?"""
    return any(overlaps(e, {"start": s, "end": t}, tol=2.0) for e in evidence for s, t in spans)


def run(systems: list[str], model: str, limit: int | None) -> None:
    done = {(r["id"], r["system"], r["model"]) for r in load_jsonl(RUNS)}
    RUNS.parent.mkdir(exist_ok=True)
    indexes = {}
    for q in load_jsonl(QA)[:limit]:
        for name in systems:
            if (q["id"], name, model) in done:
                continue
            index = indexes.setdefault(q["video"], VideoIndex(q["video"]))
            t0 = time.perf_counter()
            res = SYSTEMS[name](index, prompt(q), llm=Claude(model=model))
            rec = {"id": q["id"], "video": q["video"], "type": q["type"], "system": name, "model": model,
                   "gold": q["answer"], "correct": res.choice == q["answer"],
                   "localized": localized(res.evidence, q["spans"]),
                   "wall_s": round(time.perf_counter() - t0, 1), **res.to_dict()}
            with RUNS.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"{q['id']:8s} {name:8s} {res.choice} (gold {q['answer']}) "
                  f"${res.usage.get('cost_usd', 0):.3f} {res.error}")


def report() -> list[dict]:
    # re-score localization against the current annotations (spans were corrected after review)
    spans = {q["id"]: q["spans"] for q in load_jsonl(QA)}
    groups = defaultdict(list)
    for r in load_jsonl(RUNS):
        r["localized"] = localized(r["evidence"], spans[r["id"]])
        groups[(r["model"], r["system"], "all")].append(r)
        groups[(r["model"], r["system"], r["type"])].append(r)
    rows = []
    for (model, system, qtype), rs in sorted(groups.items()):
        grounded = [r["grounded"] for r in rs if r["grounded"] is not None]
        rows.append({
            "model": model, "system": system, "type": qtype, "n": len(rs),
            "accuracy": round(100 * np.mean([r["correct"] for r in rs]), 1),
            "localized": round(100 * np.mean([r["localized"] for r in rs]), 1),
            "evidence_verified": round(100 * np.mean(grounded), 1) if grounded else None,
            "llm_calls": round(np.mean([r["usage"]["calls"] for r in rs]), 1),
            "tool_calls": round(np.mean([len(r["trace"]) for r in rs]), 1),
            "input_tokens": int(np.mean([r["usage"]["input_tokens"] + r["usage"]["cache_read"]
                                         + r["usage"]["cache_write"] for r in rs])),
            "latency_s": round(float(np.median([r["wall_s"] for r in rs])), 1),
            "cost_usd": round(float(np.mean([r["usage"]["cost_usd"] for r in rs])), 4),
            "errors": sum(bool(r["error"]) for r in rs),
        })
    for row in rows:
        print(row)
    (config.RESULTS_DIR / "qa_summary.json").write_text(json.dumps(rows, indent=1))
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--systems", nargs="+", default=["baseline", "agent"])
    p.add_argument("--model", default=config.CLAUDE_MODEL)
    p.add_argument("--limit", type=int)
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if not args.report:
        run(args.systems, args.model, args.limit)
    report()


if __name__ == "__main__":
    main()
