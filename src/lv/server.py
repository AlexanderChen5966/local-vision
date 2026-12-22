"""本機網頁（FastAPI）：收據記帳，可切換「Laya 快篩」。版面參考 local-translate 的 lt-web。

lv-web                 啟動後打開 http://127.0.0.1:8766
圖片只在記憶體裡處理、不寫入硬碟；CSV 由網頁產生。只聽 127.0.0.1，不對區網開放。

GET  /api/env              Ollama 與 Laya 的狀態
POST /api/ollama/load      預先載入視覺模型；/api/ollama/unload 卸載
POST /api/laya/load        載入 Laya（vegaml）並用答案檔的 fit 訓練；/api/laya/unload 卸載
POST /api/ledger           {"name": 檔名, "image": base64, "laya": bool} → 一張收據的記帳列、各類別總額、提醒
"""
from __future__ import annotations

import argparse
import base64
import binascii
import importlib.util
import io
import threading
import time

import httpx
import uvicorn
from fastapi import Body, FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from .categorize import Categorizer, load_spec
from .config import ROOT, load_config
from .ledger import COLUMNS, category_totals, ledger_rows
from .ollama import VisionClient
from .receipt import extract

WEB_DIR = ROOT / "web"
MAX_IMAGE_BYTES = 20 * 1024 * 1024


class Engine:
    """同一時間只處理一張收據（模型共用 GPU，排隊比較穩）；Laya 第一次用到時才載入並 fit。"""

    def __init__(self):
        self.cfg = load_config()["vision"]
        self.client = VisionClient(self.cfg)
        self.spec = load_spec()
        self.categorizer = Categorizer(self.client, self.spec)
        self.hybrid = None           # HybridCategorizer，fit 過才有
        self.laya_info: dict | None = None
        self.lock = threading.Lock()
        self.busy = False

    # ---- Laya ----
    @staticmethod
    def laya_installed() -> bool:
        return importlib.util.find_spec("laya") is not None

    def load_laya(self) -> dict:
        if not self.laya_installed():
            raise RuntimeError("沒有安裝 Laya：先執行 uv sync --extra laya，再用 uv run --extra laya lv-web 啟動")
        if self.hybrid is None:
            from .laya_judge import build_hybrid
            t = time.monotonic()
            self.hybrid, rep = build_hybrid(self.categorizer, self.spec)
            self.laya_info = {"n_fit": rep["n_fit"], "n_calibrate": rep["n_calibrate"],
                              "seconds": round(time.monotonic() - t, 1)}
        return self.laya_info

    def unload_laya(self) -> None:
        self.hybrid, self.laya_info = None, None
        try:
            import gc

            import torch
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except ImportError:
            pass

    # ---- 記帳 ----
    def ledger(self, name: str, image: bytes, use_laya: bool) -> dict:
        with self.lock:
            self.busy = True
            try:
                if use_laya:
                    self.load_laya()
                categorizer = self.hybrid if use_laya else self.categorizer
                t = time.monotonic()
                r = extract(self.client, io.BytesIO(image))
                if r.receipt is None:
                    return {"name": name, "ok": False, "error": r.errors[-1] if r.errors else "抽取失敗",
                            "extract_seconds": r.seconds}
                t2 = time.monotonic()
                rows, warnings = ledger_rows(r.receipt, categorizer)
                return {
                    "name": name, "ok": True, "store": r.receipt.store, "date": r.receipt.date,
                    "total": r.receipt.total, "rows": [dict(zip(COLUMNS, x.values())) for x in rows],
                    "totals": category_totals(rows, list(self.spec["categories"])), "warnings": warnings,
                    "extract_seconds": r.seconds, "classify_seconds": round(time.monotonic() - t2, 2),
                    "seconds": round(time.monotonic() - t, 2), "attempts": r.attempts, "laya": use_laya,
                }
            finally:
                self.busy = False


def ollama_status(host: str, model: str) -> dict:
    try:
        tags = httpx.get(f"{host}/api/tags", timeout=2).json()
        ps = httpx.get(f"{host}/api/ps", timeout=2).json()
    except httpx.HTTPError:
        return {"running": False, "model": model}
    return {"running": True, "model": model,
            "has_model": any(m["name"] == model for m in tags.get("models", [])),
            "loaded": [m["name"] for m in ps.get("models", [])]}


def create_app() -> FastAPI:
    eng = Engine()
    host = eng.cfg.get("host", "http://localhost:11434").rstrip("/")
    app = FastAPI(title="地端記帳")

    def run(fn, *args):
        """預期內的錯誤回 400，訊息顯示在網頁上。"""
        try:
            return fn(*args)
        except (RuntimeError, ValueError, httpx.HTTPError) as e:
            raise HTTPException(400, str(e) or type(e).__name__)

    @app.get("/api/env")
    def get_env() -> dict:
        return {"busy": eng.busy, "categories": list(eng.spec["categories"]),
                "ollama": ollama_status(host, eng.client.model),
                "laya": {"installed": eng.laya_installed(), "loaded": eng.hybrid is not None, "info": eng.laya_info,
                         "fit_rows": len(eng.spec.get("fit", {}))}}

    def ollama_keep(keep_alive) -> None:
        r = httpx.post(f"{host}/api/generate", json={"model": eng.client.model, "keep_alive": keep_alive}, timeout=300)
        r.raise_for_status()

    @app.post("/api/ollama/load")
    def ollama_load() -> dict:
        run(ollama_keep, eng.cfg.get("keep_alive", "30m"))
        return {"msg": f"已載入 {eng.client.model}"}

    @app.post("/api/ollama/unload")
    def ollama_unload() -> dict:
        if eng.busy:
            raise HTTPException(409, "記帳進行中，請等目前這張處理完")
        run(ollama_keep, 0)
        return {"msg": f"已卸載 {eng.client.model}"}

    @app.post("/api/laya/load")
    def laya_load() -> dict:
        with eng.lock:
            info = run(eng.load_laya)
        return {"msg": f"Laya 已載入：{info['n_fit']} 筆訓練、{info['n_calibrate']} 筆校準（{info['seconds']}s）"}

    @app.post("/api/laya/unload")
    def laya_unload() -> dict:
        with eng.lock:
            eng.unload_laya()
        return {"msg": "已卸載 Laya"}

    @app.post("/api/ledger")
    def post_ledger(name: str = Body(...), image: str = Body(...), laya: bool = Body(False)) -> dict:
        try:
            data = base64.b64decode(image.split(",", 1)[-1], validate=True)  # 接受 data URL 或純 base64
        except (binascii.Error, ValueError):
            raise HTTPException(400, "圖片不是 base64")
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(400, "圖片超過 20 MB")
        try:
            return run(eng.ledger, name, data, laya)
        except OSError as e:  # PIL 打不開
            raise HTTPException(400, f"打不開這張圖：{e}")
        except httpx.ConnectError:
            raise HTTPException(400, f"連不到 Ollama（{host}）：請先啟動 Ollama")

    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


def main() -> None:
    p = argparse.ArgumentParser(description="地端記帳：本機網頁")
    p.add_argument("--port", type=int, default=8766)
    args = p.parse_args()
    print(f"打開 http://127.0.0.1:{args.port}", flush=True)
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port, log_level="warning")  # 只聽本機


if __name__ == "__main__":
    main()
