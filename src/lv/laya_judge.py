"""Laya（Convai Innovations 的判斷模型，pip 套件 laya==0.6.0）：只回答選擇／是非題、不產生文字，全在本機跑。

兩種引擎：
  ml    laya-multilingual（mmBERT 編碼器，只吃文字，快）
  vega  laya.Agent(vegaml=True)（0.8B Qwen 當讀取器，看得到圖，較慢）
回答帶 probabilities、prediction_set、route（auto／review）；官方建議依 route 決定要不要人工確認，不要自己設信心門檻。
要先 `uv sync --extra laya`。權重第一次下載後預設離線（HF_HUB_OFFLINE=1），要重新下載時把它設成 0。
"""
from __future__ import annotations

import os
from pathlib import Path

ENGINES = {"ml": "multilingual 編碼器", "vega": "vegaml 0.8B"}


def load_agent(engine: str):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import laya  # 延後載入：torch 很大，不用 Laya 的指令不必付這個成本
    if engine == "ml":
        return laya.Agent("convaiinnovations/laya-multilingual")
    if engine == "vega":
        return laya.Agent(vegaml=True)
    raise ValueError(f"不認識的引擎：{engine}（可用 {'、'.join(ENGINES)}）")


def summarize(answer: dict) -> dict:
    """只留評估要記錄的欄位；編碼器沒有 route、prediction_set，填 None。"""
    probs = {k: round(v, 3) for k, v in answer["probabilities"].items()} if answer.get("probabilities") else None
    return {"probabilities": probs, "route": answer.get("route"), "prediction_set": answer.get("prediction_set")}


class LayaCategorizer:
    """收據品項分類：選擇題，選項是 item_categories.json 的 5 類加定義。

    邊界規則不放進題目說明：調整組 14 項試過，放了 vegaml 從 12/14 掉到 7/14（幾乎都答餐飲）、multilingual 8→7。
    """

    def __init__(self, agent, spec: dict):
        self.agent = agent
        self.questions = {"category": {
            "type": "choice",
            "instructions": "這個收據品項屬於哪一類？",
            "criteria": spec["categories"]}}

    def state(self, name: str) -> str:
        return f"品項：{name}"

    def fit(self, labels: dict[str, str]) -> dict:
        """用標註（品名 → 類別）訓練判斷頭並校準，只有 vega 引擎有（Laya 內部留 1/4 校準）。回傳 Laya 的報告。"""
        return self.agent.fit([{"state": self.state(n), "gold": {"category": c}} for n, c in labels.items()],
                              questions=self.questions)

    def classify(self, name: str) -> tuple[str, float, dict]:
        """回傳（類別, 最高選項的機率, 其他欄位）。"""
        a = self.agent.predict(self.state(name), self.questions)["answers"]["category"]
        return a["choice"], round(a["probabilities"][a["choice"]], 3), summarize(a)


def choose_from_image(agent, image: Path | str, choices: list[str]) -> tuple[str, float, dict]:
    """角色辨識：直接給圖，讓 Laya 從角色清單選（只有 vega 引擎看得到圖）。"""
    q = {"character": {"type": "choice", "instructions": "圖中是哪個角色？",
                       "criteria": {c: c for c in choices}}}
    a = agent.predict(image=str(image), questions=q)["answers"]["character"]
    return a["choice"], round(a["probabilities"][a["choice"]], 3), summarize(a)


def same_character(agent, answer: str, truth: str) -> tuple[bool, float]:
    """是非題：模型的回答和正確答案是不是同一個角色。回傳（判定, 是的機率）；機率 ≥ 0.5 算同一個。"""
    q = {"same": {"type": "noul", "instructions": f"這段回答說的角色，和「{truth}」是同一個角色嗎？"
                                                  "（不同語言或地區的譯名算同一個）"}}
    p = agent.predict(f"回答：{answer}", q)["answers"]["same"]["noul"]
    return p >= 0.5, round(p, 3)


class HybridCategorizer:
    """記帳用：先問 fit 過的 Laya，route＝auto 就用它的答案，否則交給 fallback（qwen3-vl 的 Categorizer）。

    介面和 Categorizer.classify 相同；第三項的 source 是實際採用誰的答案（laya 或 fallback 的模型名稱）。
    """

    def __init__(self, laya: LayaCategorizer, fallback):
        self.laya, self.fallback = laya, fallback
        self.name = "laya＋" + fallback.name

    def classify(self, name: str) -> tuple[str, float | None, dict]:
        cat, conf, extra = self.laya.classify(name)
        if extra["route"] == "auto":
            return cat, conf, {**extra, "source": "laya"}
        cat2, conf2, _ = self.fallback.classify(name)
        return cat2, conf2, {**extra, "source": self.fallback.name, "laya_choice": cat}


def build_hybrid(fallback, spec: dict) -> tuple[HybridCategorizer, dict]:
    """載入 vega 引擎、用答案檔的 fit 標註訓練判斷頭（每次約幾秒），回傳（混合分類器, fit 報告）。"""
    laya = LayaCategorizer(load_agent("vega"), spec)
    report = laya.fit(spec["fit"])
    return HybridCategorizer(laya, fallback), report
