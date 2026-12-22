"""呼叫 Ollama 的視覺模型：圖片轉成 base64，跟文字一起放在同一則訊息裡送出（多模態輸入）。"""
from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
from PIL import Image, ImageOps


@dataclass
class Reply:
    text: str
    seconds: float
    prompt_tokens: int      # 圖片也會換算成 token，圖越大越多
    output_tokens: int
    logprobs: list[dict] | None = None   # 有要求時才有：每個輸出 token 的 token、logprob


def encode_image(path: Path | str, max_side: int) -> str:
    """讀圖、依 EXIF 轉正（手機照片常是橫的）、長邊縮到 max_side，轉成 PNG 的 base64。"""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


class VisionClient:
    def __init__(self, cfg: dict):
        self.model = cfg["model"]
        self.url = cfg.get("host", "http://localhost:11434").rstrip("/") + "/api/chat"
        self.options = {"temperature": cfg.get("temperature", 0), "num_predict": cfg.get("num_predict", 1024)}
        self.keep_alive = cfg.get("keep_alive", "30m")
        self.max_side = cfg.get("max_side", 1280)
        self.client = httpx.Client(timeout=300)

    def chat(self, prompt: str, images: list[Path | str], system: str | None = None,
             schema: dict | None = None, logprobs: bool = False) -> Reply:
        """schema 有給時用 Ollama 的結構化輸出（format＝JSON schema），模型只能回符合格式的 JSON。"""
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt,
                         "images": [encode_image(p, self.max_side) for p in images]})
        body = {"model": self.model, "stream": False, "think": False, "keep_alive": self.keep_alive,
                "options": self.options, "messages": messages}
        if schema:
            body["format"] = schema
        if logprobs:
            body["logprobs"] = True
        t = time.monotonic()
        r = self.client.post(self.url, json=body)
        if r.status_code == 404:
            raise RuntimeError(f"Ollama 找不到模型 {self.model}：先執行 ollama pull {self.model}")
        r.raise_for_status()
        d = r.json()
        return Reply(d["message"]["content"], round(time.monotonic() - t, 2),
                     d.get("prompt_eval_count", 0), d.get("eval_count", 0), d.get("logprobs"))
