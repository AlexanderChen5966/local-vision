"""用 item_categories.json 量品項分類正確率，只給品名文字（不看圖），比較幾種方法。

    uv run python scripts/evaluate_categories.py [--methods rule vlm text] [--set tune holdout] [--tag 說明]

rule  A 對照表：關鍵字規則，沒命中歸「其他」
vlm   B 視覺模型（config.yaml 的 vision.model）只給文字
text  C 文字模型（預設 qwen3:8b，think: false）
laya_ml / laya_vega  D Laya 選擇題（multilingual 編碼器／vegaml 0.8B；要先 uv sync --extra laya）
laya_vega_fit  D Laya vegaml 先用答案檔的 fit（150 個標註品名）訓練判斷頭＋校準，再評估
hybrid  E 混合（lv-ledger --laya）：fit 過的 Laya 判 route＝auto 就用，其餘交給視覺模型
每個方法印整體／各類別／易錯品項正確率、混淆（答案→回答）、每項平均耗時。
LLM 方法另外看信心低於 --threshold 的改成「待確認」：待確認的比例、剩下部分的正確率。
Laya 有 route 時另外看 route＝review 的比例和 auto 那部分的正確率（官方建議依 route，不設門檻）。
結果寫在 runs/<時間>_categories[_tag].jsonl。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lv.categorize import Categorizer, classify_rule, load_spec  # noqa: E402
from lv.config import load_config  # noqa: E402
from lv.ollama import VisionClient  # noqa: E402

METHODS = {"rule": "A 對照表", "vlm": "B 視覺模型", "text": "C 文字模型",
           "laya_ml": "D Laya multilingual", "laya_vega": "D Laya vegaml", "laya_vega_fit": "D Laya vegaml＋fit",
           "hybrid": "E 混合 Laya＋視覺模型"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", choices=METHODS, default=["rule", "vlm", "text"])
    p.add_argument("--set", nargs="+", choices=["tune", "holdout"], default=["tune", "holdout"], dest="sets")
    p.add_argument("--text-model", default="qwen3:8b")
    p.add_argument("--threshold", type=float, default=0.6, help="信心低於這個算待確認")
    p.add_argument("--tag", default="")
    args = p.parse_args()
    spec = load_spec()
    cfg = load_config()["vision"]
    items = [(s, name, cat) for s in args.sets for name, cat in spec[s].items()]
    tricky = set(spec["tricky"])

    classifiers, fit_reports = {}, {}
    for m in args.methods:
        if m == "rule":
            classifiers[m] = lambda name: (classify_rule(name), None, None)
        elif m == "hybrid":
            from lv.laya_judge import build_hybrid
            c, rep = build_hybrid(Categorizer(VisionClient(cfg), spec), spec)
            c.fallback.classify("暖機")
            c.classify("暖機")
            fit_reports[m] = {k: rep[k] for k in ("n_fit", "n_calibrate", "serving")}
            classifiers[m] = c.classify
        elif m.startswith("laya_"):
            from lv.laya_judge import LayaCategorizer, load_agent
            c = LayaCategorizer(load_agent("ml" if m == "laya_ml" else "vega"), spec)
            if m == "laya_vega_fit":
                rep = c.fit(spec["fit"])
                cal = rep.get("calibration") or {}
                print(f"fit：{rep['n_fit']} 筆訓練、{rep['n_calibrate']} 筆校準｜使用判斷頭 {rep['serving'] or '無'}"
                      f"｜review 線 {cal.get('band')}", flush=True)
                fit_reports[m] = {k: rep[k] for k in ("n_fit", "n_calibrate", "serving", "kept")} | {
                    "band": cal.get("band"), "head": rep["heads"].get("category")}
            c.classify("暖機")
            classifiers[m] = c.classify
        else:
            c = Categorizer(VisionClient(cfg if m == "vlm" else {**cfg, "model": args.text_model}), spec)
            c.classify("暖機")  # 載入模型，避免第一項的耗時算進去
            classifiers[m] = c.classify

    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    out_path = runs / f"{datetime.now():%Y%m%d-%H%M%S}_categories{'_' + args.tag if args.tag else ''}.jsonl"
    results = {m: [] for m in args.methods}
    with out_path.open("w", encoding="utf-8") as out:
        out.write(json.dumps({"type": "meta", "methods": args.methods, "sets": args.sets,
                              "vision_model": cfg["model"], "text_model": args.text_model}, ensure_ascii=False) + "\n")
        for m in args.methods:  # 一個方法跑完再換下一個，避免兩個模型輪流載入
            print(f"== {METHODS[m]}", flush=True)
            for s, name, want in items:
                t = time.monotonic()
                got, conf, error, extra = None, None, None, None
                try:
                    got, conf, extra = classifiers[m](name)
                    extra = extra if isinstance(extra, dict) else None  # LLM 的第三項是原始回覆，不記
                except ValidationError as e:
                    error = str(e)
                seconds = round(time.monotonic() - t, 3)
                ok = got == want
                route = extra and extra.get("route")
                results[m].append({"set": s, "name": name, "want": want, "got": got, "ok": ok, "seconds": seconds,
                                   "confidence": conf, "route": route})
                if not ok:
                    print(f"  ✗ [{s}] {name}：答案 {want}，回答 {got or '輸出格式錯誤'}"
                          f"{f'（信心 {conf}）' if conf is not None else ''}", flush=True)
                out.write(json.dumps({"type": "sample", "method": m, "set": s, "name": name, "want": want,
                                      "got": got, "confidence": conf, "ok": ok, "tricky": name in tricky,
                                      "seconds": seconds, "laya": extra,
                                      "error": error}, ensure_ascii=False) + "\n")
        summary = {}
        print()
        for m, rows in results.items():
            summary[m] = report(METHODS[m], rows, list(spec["categories"]), tricky, args.sets, args.threshold)
        out.write(json.dumps({"type": "summary", **summary, "fit": fit_reports}, ensure_ascii=False, default=str) + "\n")
    print(f"紀錄：{out_path.relative_to(ROOT)}")


def report(label: str, rows: list[dict], cats: list[str], tricky: set[str], sets: list[str],
           threshold: float) -> dict:
    def acc(rs: list[dict]) -> str:
        return f"{sum(r['ok'] for r in rs)}/{len(rs)}"

    by_set = {s: acc([r for r in rows if r["set"] == s]) for s in sets}
    by_cat = {c: acc([r for r in rows if r["want"] == c]) for c in cats}
    hard = acc([r for r in rows if r["name"] in tricky])
    confusion = Counter(f"{r['want']}→{r['got']}" for r in rows if not r["ok"])
    avg = round(sum(r["seconds"] for r in rows) / len(rows), 3)
    print(f"{label}：{'、'.join(f'{s} {v}' for s, v in by_set.items())}｜易錯 {hard}｜每項 {avg}s")
    print(f"  各類別：{'、'.join(f'{c} {v}' for c, v in by_cat.items())}")
    if confusion:
        print(f"  混淆：{'、'.join(f'{k} ×{n}' for k, n in confusion.most_common())}")
    result = {"by_set": by_set, "by_category": by_cat, "tricky": hard, "confusion": dict(confusion), "avg_seconds": avg}
    if any(r["confidence"] is not None for r in rows):
        low = [r for r in rows if r["confidence"] is None or r["confidence"] < threshold]
        sure = [r for r in rows if r not in low]
        wrong = [r for r in rows if not r["ok"]]
        print(f"  信心 < {threshold} 待確認 {len(low)}/{len(rows)}（其中答錯 {sum(not r['ok'] for r in low)}）"
              f"｜其餘正確率 {acc(sure)}｜答錯的信心：{'、'.join(str(r['confidence']) for r in wrong) or '無'}")
        result.update(pending=len(low), pending_wrong=sum(not r["ok"] for r in low), confident=acc(sure))
    if any(r["route"] for r in rows):
        review = [r for r in rows if r["route"] != "auto"]
        auto = [r for r in rows if r["route"] == "auto"]
        print(f"  route＝review {len(review)}/{len(rows)}（其中答錯 {sum(not r['ok'] for r in review)}）"
              f"｜auto 正確率 {acc(auto) if auto else '無'}")
        result.update(review=len(review), auto=acc(auto) if auto else None)
    return result


if __name__ == "__main__":
    main()
