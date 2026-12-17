import base64
import datetime
import json
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import Settings

T = TypeVar("T")

_EMBEDDER_CACHE: dict[str, Any] = {}
_QUERY_EMBED_CACHE: dict[tuple[str, str], list[float]] = {}
_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)
_DAILY_CAP_LOCK = threading.Lock()
_DAILY_CAP_STATE: dict[str, Any] = {"date": "", "count": 0}


class DailyQuotaExceededError(RuntimeError):
    """Raised when the global daily Gemini call cap is reached."""


def reset_daily_cap_for_tests() -> None:
    with _DAILY_CAP_LOCK:
        _DAILY_CAP_STATE["date"] = ""
        _DAILY_CAP_STATE["count"] = 0


def check_and_increment_daily_cap(cap: int) -> None:
    if cap <= 0:
        return
    today = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d")
    with _DAILY_CAP_LOCK:
        if _DAILY_CAP_STATE["date"] != today:
            _DAILY_CAP_STATE["date"] = today
            _DAILY_CAP_STATE["count"] = 0
        if _DAILY_CAP_STATE["count"] >= cap:
            raise DailyQuotaExceededError("Demo limit reached for today, please try again tomorrow.")
        _DAILY_CAP_STATE["count"] += 1


class LLMService:
    """Centralized Gemini LLM (langchain-google-genai) + local sentence-transformers embeddings."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model_name = settings.gemini_model
        self.vision_model_name = settings.gemini_vision_model
        self.api_key = settings.gemini_api_key.strip()

    @property
    def is_configured(self) -> bool:
        """Return True when GEMINI_API_KEY is set."""
        return bool(self.api_key)

    @property
    def embeddings_ready(self) -> bool:
        """Return True when local sentence-transformers embeddings are enabled."""
        return self.settings.local_embeddings_enabled

    def get_chat_model(
        self,
        model_name: str | None = None,
        temperature: float = 0.1,
        max_output_tokens: int = 1400,
    ) -> ChatGoogleGenerativeAI:
        if not self.is_configured:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in .env to enable "
                "Gemini responses and vision chart parsing."
            )
        return ChatGoogleGenerativeAI(
            model=model_name or self.model_name,
            google_api_key=self.api_key,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout=30,
        )

    def _call_with_retry(self, fn: Callable[[], T]) -> T:
        """Retry Gemini calls when hitting free-tier rate limits (429 / ResourceExhausted)."""
        check_and_increment_daily_cap(self.settings.gemini_daily_cap)
        max_retries = max(1, self.settings.gemini_max_retries)
        base_delay = max(1.0, self.settings.gemini_retry_delay_seconds)

        for attempt in range(max_retries):
            try:
                return fn()
            except Exception as exc:
                msg = str(exc).lower()
                is_rate_limit = any(
                    hint in msg
                    for hint in ("429", "rate limit", "resourceexhausted", "quota", "too many")
                )
                if not is_rate_limit or attempt == max_retries - 1:
                    raise
                wait_s = base_delay * (attempt + 1)
                time.sleep(wait_s)
        raise RuntimeError("Unreachable retry state")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Compute dense embeddings locally using sentence-transformers."""
        if not texts:
            return []
        if not self.settings.local_embeddings_enabled:
            return []

        model_name = self.settings.embedding_model
        if model_name not in _EMBEDDER_CACHE:
            try:
                import os
                from concurrent.futures import ThreadPoolExecutor

                os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
                os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "8")
                os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "12")
                from sentence_transformers import SentenceTransformer

                pool = ThreadPoolExecutor(max_workers=1)
                try:
                    fut = pool.submit(SentenceTransformer, model_name)
                    _EMBEDDER_CACHE[model_name] = fut.result(timeout=15)
                finally:
                    pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                _EMBEDDER_CACHE[model_name] = None

        embedder = _EMBEDDER_CACHE[model_name]
        if embedder is None:
            return []
        if len(texts) == 1:
            cache_key = (model_name, texts[0])
            if cache_key in _QUERY_EMBED_CACHE:
                return [_QUERY_EMBED_CACHE[cache_key]]
        vectors = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        result = [vec.tolist() for vec in vectors]
        if len(texts) == 1 and result:
            if len(_QUERY_EMBED_CACHE) > 512:
                _QUERY_EMBED_CACHE.clear()
            _QUERY_EMBED_CACHE[(model_name, texts[0])] = result[0]
        return result

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.1,
        max_tokens: int = 1400,
    ) -> str:
        llm = self.get_chat_model(temperature=temperature, max_output_tokens=max_tokens)
        lc_messages = _to_langchain_messages(messages)
        result = self._call_with_retry(lambda: llm.invoke(lc_messages))
        return _extract_text(result.content)

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        max_tokens: int = 1800,
    ) -> dict[str, Any]:
        llm = self.get_chat_model(temperature=temperature, max_output_tokens=max_tokens)
        lc_messages = _to_langchain_messages(messages)
        # Ensure strict JSON output instruction
        lc_messages.append(
            HumanMessage(content="Return ONLY valid JSON without markdown fences or extra text.")
        )
        result = self._call_with_retry(lambda: llm.invoke(lc_messages))
        raw = _extract_text(result.content)
        cleaned = _JSON_FENCE_RE.sub("", raw).strip()
        return json.loads(cleaned or "{}")

    def describe_chart_or_figure(
        self,
        image_path: Path,
        caption: str = "",
        page_number: int = 1,
    ) -> str:
        """Analyze an extracted chart or figure image using Gemini Vision."""
        image_bytes = image_path.read_bytes()
        b64 = base64.b64encode(image_bytes).decode("ascii")
        prompt = (
            "You are analyzing an extracted chart, diagram, or figure from page "
            f"{page_number} of a document.\n"
            "Extract all quantitative data, axis labels, legend categories, trends, "
            "and key takeaways accurately. If there is a table or numbers inside the graphic, "
            "list them clearly.\n"
        )
        if caption:
            prompt += f"Surrounding caption: {caption}\n"
        prompt += "Keep the summary concise, factual, and richly searchable."

        llm = self.get_chat_model(
            model_name=self.vision_model_name,
            temperature=0.1,
            max_output_tokens=500,
        )
        msg = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]
        )
        result = self._call_with_retry(lambda: llm.invoke([msg]))
        return _extract_text(result.content)


def _to_langchain_messages(messages: list[dict[str, Any]]) -> list[Any]:
    converted: list[Any] = []
    for item in messages:
        role = str(item.get("role", "user")).lower()
        content = item.get("content", "")
        if role == "system":
            converted.append(SystemMessage(content=content))
        else:
            converted.append(HumanMessage(content=content))
    return converted


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts).strip()
    return str(content or "").strip()
