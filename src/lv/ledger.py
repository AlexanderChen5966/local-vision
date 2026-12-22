"""收據 → 記帳列：lv-extract 抽品項 → 每個品項分類（視覺模型只給品名文字，步驟 2 勝出的方法）。

折扣屬於整張收據，不屬於單一品項：品項加總比合計多時，差額寫成一列「折扣」（負數、類別「其他」）。
收據 schema 沒有抽折扣欄位，所以折扣是由合計推算的；品項加總比合計少（可能漏抽或金額抄錯）就提醒。
"""
from __future__ import annotations

from dataclasses import dataclass

from pydantic import ValidationError

from .categorize import OTHER, Categorizer
from .receipt import Receipt

COLUMNS = ["日期", "店名", "品名", "數量", "金額", "類別", "信心", "判斷來源"]
DISCOUNT = "折扣"


@dataclass
class Row:
    date: str
    store: str
    name: str
    quantity: int
    amount: int
    category: str
    confidence: float | None
    source: str = ""          # 誰判的類別：模型名稱或 laya；折扣列空白

    def values(self) -> list:
        return [self.date, self.store, self.name, self.quantity, self.amount, self.category,
                "" if self.confidence is None else self.confidence, self.source]


def ledger_rows(receipt: Receipt, categorizer: Categorizer) -> tuple[list[Row], list[str]]:
    """回傳（記帳列, 提醒）。分類輸出格式錯誤的品項歸「其他」並提醒。

    categorizer 是 Categorizer 或介面相同的 HybridCategorizer（--laya）。
    """
    rows, warnings = [], []
    for item in receipt.items:
        source = categorizer.name
        try:
            cat, conf, extra = categorizer.classify(item.name)
            if isinstance(extra, dict):
                source = extra.get("source", source)
        except ValidationError:
            cat, conf = OTHER, None
            warnings.append(f"「{item.name}」分類失敗，先歸{OTHER}")
        rows.append(Row(receipt.date, receipt.store, item.name, item.quantity, item.amount, cat, conf, source))
    gap = receipt.total - sum(i.amount for i in receipt.items)
    if gap < 0:
        rows.append(Row(receipt.date, receipt.store, DISCOUNT, 1, gap, OTHER, None))
    elif gap > 0:
        warnings.append(f"品項加總比合計 {receipt.total} 少 {gap}，可能漏抽品項或金額抄錯")
    return rows, warnings


def category_totals(rows: list[Row], categories: list[str]) -> dict[str, int]:
    totals = dict.fromkeys(categories, 0)
    for r in rows:
        totals[r.category] = totals.get(r.category, 0) + r.amount
    return totals
