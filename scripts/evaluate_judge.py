"""比較「模型回答和正確答案是不是同一個角色」的判斷方法，和人工判斷的一致率。

    uv run --extra laya python scripts/evaluate_judge.py [--judge exact alias laya_ml laya_vega] [--run runs/xxx.jsonl] [--tag 說明]

exact      字串完全相同（去掉空白）
alias      和正確答案或 judge_cases.json 的別名完全相同
laya_ml / laya_vega  Laya 是非題，「是」的機率 ≥ 0.5 算同一個（multilingual 編碼器／vegaml 0.8B）
題目：judge_cases.json（別名、名字像但錯、描述）＋一次 evaluate_characters.py 開放式的實際回答
（預設最新一個有開放式的紀錄；那批回答不是完全對就是根本錯，人工判斷＝字串完全相同）。
結果寫在 runs/<時間>_judge[_tag].jsonl。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

JUDGES = {"exact": "字串完全相同", "alias": "別名表", "laya_ml": "Laya multilingual", "laya_vega": "Laya vegaml"}


def norm(s: str) -> str:
    return "".join(s.split())


def real_cases(run: Path | None) -> tuple[list[dict], Path | None]:
    files = [run] if run else sorted((ROOT / "runs").glob("*_characters*.jsonl"), reverse=True)
    for f in files:
        rows = [json.loads(line) for line in f.open(encoding="utf-8")]
        cases = [{"kind": "實際回答", "answer": r["got"]["character"], "truth": r["want"],
                  "same": norm(r["got"]["character"]) == norm(r["want"])}
                 for r in rows if r.get("type") == "sample" and r["mode"] == "open" and r["got"]]
        if cases:
            return cases, f
    return [], None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--judge", nargs="+", choices=JUDGES, default=list(JUDGES))
    p.add_argument("--run", type=Path, help="evaluate_characters.py 的紀錄（要有 open 模式）")
    p.add_argument("--tag", default="")
    args = p.parse_args()
    spec = json.loads((ROOT / "judge_cases.json").read_text(encoding="utf-8"))
    aliases = spec["aliases"]
    real, run_path = real_cases(args.run)
    cases = spec["cases"] + real
    print(f"題目：judge_cases.json {len(spec['cases'])} 題＋實際回答 {len(real)} 題"
          f"{f'（{run_path.name}）' if run_path else '（找不到開放式紀錄）'}")

    judges = {}
    for j in args.judge:
        if j == "exact":
            judges[j] = lambda a, t: (norm(a) == norm(t), None)
        elif j == "alias":
            judges[j] = lambda a, t: (norm(a) in {norm(t), *map(norm, aliases.get(t, []))}, None)
        else:
            from lv.laya_judge import load_agent, same_character
            agent = load_agent(j.removeprefix("laya_"))
            same_character(agent, "暖機", "暖機")
            judges[j] = lambda a, t, agent=agent: same_character(agent, a, t)

    kinds = list(dict.fromkeys(c["kind"] for c in cases))
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    out_path = runs / f"{datetime.now():%Y%m%d-%H%M%S}_judge{'_' + args.tag if args.tag else ''}.jsonl"
    summary = {}
    with out_path.open("w", encoding="utf-8") as out:
        out.write(json.dumps({"type": "meta", "judges": args.judge, "run": run_path and run_path.name},
                             ensure_ascii=False) + "\n")
        for j, fn in judges.items():
            print(f"== {JUDGES[j]}", flush=True)
            agree, secs = {k: [0, 0] for k in kinds}, []
            for c in cases:
                t = time.monotonic()
                got, prob = fn(c["answer"], c["truth"])
                secs.append(time.monotonic() - t)
                ok = got == c["same"]
                agree[c["kind"]][0] += ok
                agree[c["kind"]][1] += 1
                if not ok:
                    print(f"  ✗ [{c['kind']}] {c['answer'][:30]} ／ {c['truth']}：人工 {'同' if c['same'] else '不同'}，"
                          f"判成 {'同' if got else '不同'}{f'（是的機率 {prob}）' if prob is not None else ''}", flush=True)
                out.write(json.dumps({"type": "sample", "judge": j, **c, "got": got, "prob": prob, "ok": ok},
                                     ensure_ascii=False) + "\n")
            total = sum(a for a, _ in agree.values())
            summary[j] = {"agree": f"{total}/{len(cases)}", "by_kind": {k: f"{a}/{n}" for k, (a, n) in agree.items()},
                          "avg_seconds": round(sum(secs) / len(secs), 3)}
        out.write(json.dumps({"type": "summary", **summary}, ensure_ascii=False) + "\n")
    print()
    for j, s in summary.items():
        print(f"{JUDGES[j]}：一致 {s['agree']}｜{'、'.join(f'{k} {v}' for k, v in s['by_kind'].items())}"
              f"｜每題 {s['avg_seconds']}s")
    print(f"紀錄：{out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
