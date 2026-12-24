"""Optional dense embedding encoder (local fastembed / ONNX, offline after model cache).

Heavy model loading only happens when the user explicitly enables hybrid search.
An `embed_fn` callable can be injected in unit tests to avoid model downloads.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    import numpy as np

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODEL_NAME = "BAAI/bge-small-zh-v1.5"


def default_local_model_dir(root: Path | None = None) -> Path:
    env_dir = os.environ.get("TP_EMBED_MODEL_DIR")
    if env_dir:
        return Path(env_dir)
    return (root or ROOT) / ".vector_cache" / "models" / "bge-small-zh-v1.5"


class LocalEmbeddingEncoder:
    """Lazy wrapper around fastembed.TextEmbedding with L2-normalized output."""

    def __init__(self, model_dir: Path | None = None, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self.model_dir = model_dir or default_local_model_dir()
        self.model_name = model_name
        self._model = None
        self._failed_reason: str | None = None

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return (N, dim) float32 L2-normalized embeddings. Raises RuntimeError if unavailable."""
        import numpy as np

        if self._failed_reason:
            raise RuntimeError(self._failed_reason)
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        try:
            if self._model is None:
                from fastembed import TextEmbedding

                kwargs: dict = {"model_name": self.model_name}
                if self.model_dir.is_dir() and (self.model_dir / "model_optimized.onnx").is_file():
                    kwargs["specific_model_path"] = str(self.model_dir)
                    kwargs["local_files_only"] = True
                else:
                    kwargs["cache_dir"] = str(self.model_dir.parent)
                self._model = TextEmbedding(**kwargs)
            mat = np.asarray(list(self._model.embed(texts)), dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            return mat / norms
        except Exception as exc:  # noqa: BLE001
            self._failed_reason = f"向量模型不可用：{type(exc).__name__}（首次使用需下载约百 MB 模型或指定 TP_EMBED_MODEL_DIR）"
            raise RuntimeError(self._failed_reason) from exc


_ENCODER: LocalEmbeddingEncoder | None = None


def get_encoder() -> LocalEmbeddingEncoder:
    global _ENCODER
    if _ENCODER is None:
        _ENCODER = LocalEmbeddingEncoder()
    return _ENCODER


EmbedFn = Callable[[list[str]], np.ndarray]
