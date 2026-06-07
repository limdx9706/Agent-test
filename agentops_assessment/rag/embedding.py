"""轻量级嵌入客户端 -- sentence-transformers 本地模型 + 增量构建。

借鉴 local-rag-knowledge-base 项目的增量索引机制：
- content hash（SHA256）检测 chunk 是否变化
- manifest 文件记录每个 chunk 的哈希，仅在变化时重新嵌入
- 嵌入结果存入 knowledge_chunks.embedding_json 列
- 模型懒加载，首次使用时才下载/初始化

降级策略：如果模型加载失败（无网络/磁盘不足），向量化静默降级，检索回退到纯 BM25。
"""
from __future__ import annotations

import json
import logging
import os
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_MANIFEST_NAME = "vector_manifest.json"


def content_hash(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()[:16]


class EmbeddingClient:
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL", _DEFAULT_MODEL)
        self._model = None
        self._dimension = 0

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def available(self) -> bool:
        return self._model is not None

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer

            logger.info("加载嵌入模型: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name)
            self._dimension = self._model.get_sentence_embedding_dimension()
            logger.info("嵌入模型就绪, 维度=%d", self._dimension)
        except Exception:
            logger.warning("嵌入模型加载失败，将回退到纯 BM25 检索", exc_info=True)
            self._model = None

    def embed(self, texts: list[str]) -> np.ndarray:
        self.ensure_loaded()
        if self._model is None:
            raise RuntimeError("嵌入模型不可用")
        return self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def embed_single(self, text: str) -> list[float]:
        vec = self.embed([text])[0]
        return vec.tolist()


class VectorIndex:
    """增量向量索引 -- 基于 manifest 的 content hash 变更检测。

    工作流：
    1. 加载 manifest（chunk_id -> hash）
    2. 对比 DB 中每个 chunk 的 content hash
    3. 仅对新增/变化的 chunk 做嵌入
    4. 写回 DB + 更新 manifest
    """

    def __init__(self, client: EmbeddingClient, db_path: str | Path) -> None:
        self.client = client
        self.db_path = Path(db_path)
        self.manifest_path = self.db_path.parent / _MANIFEST_NAME

    def _load_manifest(self) -> dict[str, dict[str, str]]:
        if self.manifest_path.exists():
            try:
                data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                return data.get("chunks", {})
            except Exception:
                return {}
        return {}

    def _save_manifest(self, model: str, chunks: dict[str, dict[str, str]]) -> None:
        self.manifest_path.write_text(
            json.dumps({"model": model, "chunks": chunks}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def build_if_needed(self, chunks: list[dict[str, str]]) -> None:
        """检查哪些 chunk 需要嵌入，增量构建。"""
        if not self.client.available:
            return

        manifest = self._load_manifest()
        to_embed: list[dict[str, str]] = []
        updated_manifest: dict[str, dict[str, str]] = {}

        for chunk in chunks:
            cid = chunk["id"]
            h = content_hash(chunk["content"])
            entry = manifest.get(cid, {})
            if entry.get("hash") != h or not chunk.get("embedding_json"):
                to_embed.append(chunk)
            updated_manifest[cid] = {"hash": h}

        if not to_embed:
            return

        logger.info("需要嵌入 %d/%d 个 chunk", len(to_embed), len(chunks))
        texts = [c["content"] for c in to_embed]
        vectors = self.client.embed(texts)

        # 写回 DB
        from agentops_assessment.backend import database

        with database.connect(self.db_path) as conn:
            database.init_db(conn)
            for chunk, vec in zip(to_embed, vectors):
                conn.execute(
                    "UPDATE knowledge_chunks SET embedding_json = ? WHERE id = ?",
                    (json.dumps(vec.tolist()), chunk["id"]),
                )
            conn.commit()

        self._save_manifest(self.client.model_name, updated_manifest)
        logger.info("向量索引已更新")

    def load_vectors(self, chunks: list[dict[str, str]]) -> np.ndarray | None:
        """从 DB 加载所有 chunk 的向量，返回 (n, dim) 矩阵。缺失向量返回 None。"""
        vecs = []
        for chunk in chunks:
            ej = chunk.get("embedding_json")
            if ej:
                vecs.append(json.loads(ej))
            else:
                return None
        if not vecs:
            return None
        return np.array(vecs, dtype=np.float32)
