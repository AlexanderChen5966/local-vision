"""用 samples/ 的合成收據量欄位正確率。

    uv run python scripts/evaluate.py [--model qwen3-vl:8b] [--max-side 1280] [--tag 說明]

逐欄比對答案：店名、日期、總金額、品項數、品名、數量、小計。結果寫在 runs/<時間>_eval[_tag].jsonl。
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lv.config import load_config  # noqa: E402
from lv.ollama import VisionClient  # noqa: E402
from lv.receipt import extract  # noqa: E402

FIELDS = ["store", "date", "total", "item_count", "item_name", "item_qty", "item_amount"]
LABELS = {"store": "店名", "date": "日期", "total": "總金額", "item_count": "品項數",
          "item_name": "品名", "item_qty": "數量", "item_amount": "小計"}


def norm(s: str) -> str:
    return "".join(s.split())


def score(got: dict | None, ans: dict) -> dict[str, tuple[int, int]]:
    """每個欄位回傳（對的數量, 總數）。品項逐列比（照順序），少抽或多抽的列算錯。"""
    n = len(ans["items"])
    if got is None:
        return {k: (0, n if k.startswith("item_") and k != "item_count" else 1) for k in FIELDS}
    rows = list(zip(got["items"], ans["items"]))
    return {
        "store": (int(norm(got["store"]) == norm(ans["store"])), 1),
        "date": (int(got["date"] == ans["date"]), 1),
        "total": (int(got["total"] == ans["total"]), 1),
        "item_count": (int(len(got["items"]) == n), 1),
        "item_name": (sum(norm(g["name"]) == norm(a["name"]) for g, a in rows), n),
        "item_qty": (sum(g["quantity"] == a["quantity"] for g, a in rows), n),
        "item_amount": (sum(g["amount"] == a["amount"] for g, a in rows), n),
    }


def diff(got: dict | None, ans: dict) -> list[str]:
    if got is None:
        return ["抽取失敗"]
    out = [f"{LABELS[k]}：{got[k]!r} ≠ {ans[k]!r}" for k in ("store", "date", "total")
           if (norm(got[k]) != norm(ans[k]) if k == "store" else got[k] != ans[k])]
    if len(got["items"]) != len(ans["items"]):
        out.append(f"品項數：{len(got['items'])} ≠ {len(ans['items'])}")
    for g, a in zip(got["items"], ans["items"]):
        if (norm(g["name"]), g["quantity"], g["amount"]) != (norm(a["name"]), a["quantity"], a["amount"]):
            out.append(f"品項：{g['name']} x{g['quantity']} {g['amount']} ≠ {a['name']} x{a['quantity']} {a['amount']}")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--max-side", type=int)
    p.add_argument("--tag", default="")
    p.add_argument("--samples", default="samples", help="樣本資料夾（調提示詞用 samples、驗證用 samples_holdout）")
    args = p.parse_args()
    cfg = load_config()["vision"]
    if args.model:
        cfg["model"] = args.model
    if args.max_side:
        cfg["max_side"] = args.max_side
    client = VisionClient(cfg)

    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    out_path = runs / f"{datetime.now():%Y%m%d-%H%M%S}_eval{'_' + args.tag if args.tag else ''}.jsonl"
    totals = {k: [0, 0] for k in FIELDS}
    perfect, secs = 0, []
    with out_path.open("w", encoding="utf-8") as out:
        out.write(json.dumps({"type": "meta", "samples": args.samples, **cfg}, ensure_ascii=False) + "\n")
        for path in sorted((ROOT / args.samples).glob("receipt_*.png")):
            truth = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            r = extract(client, path)
            got = r.receipt.model_dump() if r.receipt else None
            sc = score(got, truth["answer"])
            for k, (ok, n) in sc.items():
                totals[k][0] += ok
                totals[k][1] += n
            problems = diff(got, truth["answer"])
            perfect += not problems
            secs.append(r.seconds)
            print(f"{path.stem}  {r.seconds:5.1f}s  {'✓ 全對' if not problems else '✗ ' + '；'.join(problems)}"
                  f"{'（重試 ' + str(r.attempts - 1) + ' 次）' if r.attempts > 1 else ''}")
            out.write(json.dumps({"type": "sample", "name": path.stem, "seconds": r.seconds, "attempts": r.attempts,
                                  "errors": r.errors, "got": got, "answer": truth["answer"], "meta": truth["meta"],
                                  "problems": problems}, ensure_ascii=False) + "\n")
        summary = {"type": "summary", "perfect": perfect, "samples": len(secs),
                   "fields": {k: round(ok / n, 3) for k, (ok, n) in totals.items()},
                   "seconds_avg": round(st.mean(secs), 2), "seconds_max": max(secs)}
        out.write(json.dumps(summary, ensure_ascii=False) + "\n")
    print(f"\n全對 {perfect}/{len(secs)} 張；每張平均 {summary['seconds_avg']}s、最多 {summary['seconds_max']}s")
    print("　".join(f"{LABELS[k]} {v:.0%}" for k, v in summary["fields"].items()))
    print(f"紀錄：{out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
