"""Optional dense embedding encoder (local fastembed / ONNX, offline after model cache).

Heavy model loading only happens when the user explicitly enables hybrid search.
An `embed_fn` callable can be injected in unit tests to avoid model downloads.

Concurrency & recovery: lazy model init and ONNX inference are serialized by an
instance lock. Failures trigger a cooldown window (default 60s) during which calls
fail fast (allowing BM25 fallback) instead of hammering a broken model on every
query; once the cooldown expires a fresh attempt is allowed so transient inference
errors or temporarily missing model mounts recover automatically without restart.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    import numpy as np

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
DEFAULT_RETRY_COOLDOWN_S = float(os.environ.get("TP_EMBED_RETRY_COOLDOWN", "60"))


def default_local_model_dir(root: Path | None = None) -> Path:
    env_dir = os.environ.get("TP_EMBED_MODEL_DIR")
    if env_dir:
        return Path(env_dir)
    return (root or ROOT) / ".vector_cache" / "models" / "bge-small-zh-v1.5"


class LocalEmbeddingEncoder:
    """Thread-safe lazy wrapper around fastembed.TextEmbedding with L2-normalized output."""

    def __init__(
        self,
        model_dir: Path | None = None,
        model_name: str = DEFAULT_MODEL_NAME,
        *,
        retry_cooldown_s: float = DEFAULT_RETRY_COOLDOWN_S,
    ) -> None:
        self.model_dir = model_dir or default_local_model_dir()
        self.model_name = model_name
        self.retry_cooldown_s = float(retry_cooldown_s)
        self._model = None
        self._failed_reason: str | None = None
        self._failed_at: float = 0.0
        self._lock = threading.RLock()

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return (N, dim) float32 L2-normalized embeddings. Raises RuntimeError if unavailable."""
        import numpy as np

        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        with self._lock:
            if self._failed_reason is not None:
                elapsed = time.monotonic() - self._failed_at
                if elapsed < self.retry_cooldown_s:
                    raise RuntimeError(self._failed_reason)
                # Cooldown elapsed -> clear and retry once to allow recovery.
                self._failed_reason = None
            try:
                if self._model is None:
                    from fastembed import TextEmbedding

                    kwargs: dict = {"model_name": self.model_name}
                    if (
                        self.model_dir.is_dir()
                        and (self.model_dir / "model_optimized.onnx").is_file()
                    ):
                        kwargs["specific_model_path"] = str(self.model_dir)
                        kwargs["local_files_only"] = True
                    else:
                        kwargs["cache_dir"] = str(self.model_dir.parent)
                    self._model = TextEmbedding(**kwargs)
                mat = np.asarray(list(self._model.embed(texts)), dtype=np.float32)
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                norms = np.where(norms == 0, 1.0, norms)
                result = mat / norms
                self._failed_reason = None
                return result
            except Exception as exc:  # noqa: BLE001
                # Drop broken model reference so recovery after cooldown re-inits cleanly.
                self._model = None
                self._failed_reason = (
                    f"向量模型不可用：{type(exc).__name__}"
                    f"（首次使用需下载约百 MB 模型或指定 TP_EMBED_MODEL_DIR；"
                    f"{int(self.retry_cooldown_s)}s 冷却后将自动重试）"
                )
                self._failed_at = time.monotonic()
                raise RuntimeError(self._failed_reason) from exc


_ENCODER: LocalEmbeddingEncoder | None = None
_ENCODER_LOCK = threading.Lock()


def get_encoder() -> LocalEmbeddingEncoder:
    global _ENCODER
    if _ENCODER is None:
        with _ENCODER_LOCK:
            if _ENCODER is None:
                _ENCODER = LocalEmbeddingEncoder()
    return _ENCODER


EmbedFn = Callable[[list[str]], Any]
