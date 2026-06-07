"""KnowledgeIndex -- 权限感知的混合检索（向量 + BM25 + RRF 融合）。

检索流程：
1. 全量读取 knowledge_chunks
2. 增量构建向量索引（EmbeddingClient + content hash manifest）
3. 向量检索（numpy 余弦相似度）+ BM25 检索（jieba + BM25 公式）
4. RRF 融合（k=60）合并两路排序
5. 权限过滤（移除用户不可见的文档）
6. 构建 citations + 生成 answer

降级策略：嵌入模型加载失败时静默回退到纯 BM25，不影响功能。

借鉴 local-rag-knowledge-base 项目：
- jieba 中文分词 + BM25(k1=1.2, b=0.75)
- RRF 融合：score = 1/(rank + k)，只需要排名不需要归一化分数
- content hash 增量索引：只在 chunk 内容变化时重新嵌入
- title 加权：标题拼两次到 content 前面
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from typing import Any

import jieba
import numpy as np

from agentops_assessment.backend import database
from agentops_assessment.rag.embedding import EmbeddingClient, VectorIndex

_K1 = 1.2
_B = 0.75
_RRF_K = 60


def tokenize(text: str) -> list[str]:
    """jieba 分词 + 英文连续匹配，统一小写。"""
    tokens: list[str] = []
    for m in re.finditer(r"[A-Za-z0-9-]+|[一-鿿]+", text.lower()):
        segment = m.group(0)
        if re.match(r"[A-Za-z0-9-]+$", segment):
            tokens.append(segment)
        else:
            tokens.extend(jieba.cut(segment))
    return tokens


def cosine_score(query_tokens: list[str], doc_tokens: list[str]) -> float:
    if not query_tokens or not doc_tokens:
        return 0.0
    q = Counter(query_tokens)
    d = Counter(doc_tokens)
    dot = sum(q[token] * d[token] for token in q.keys() & d.keys())
    q_norm = math.sqrt(sum(v * v for v in q.values()))
    d_norm = math.sqrt(sum(v * v for v in d.values()))
    if not q_norm or not d_norm:
        return 0.0
    return dot / (q_norm * d_norm)


def _bm25_score(
    query_tokens: list[str],
    doc_tf: Counter,
    doc_len: int,
    avg_dl: float,
    idf: dict[str, float],
) -> float:
    score = 0.0
    for token in query_tokens:
        if token not in idf:
            continue
        tf = doc_tf.get(token, 0)
        idf_val = idf[token]
        numerator = tf * (_K1 + 1)
        denominator = tf + _K1 * (1 - _B + _B * doc_len / avg_dl) if avg_dl > 0 else tf + _K1
        score += idf_val * numerator / denominator
    return score


def _rrf_fuse(
    vector_ranking: list[tuple[str, float]],
    bm25_ranking: list[tuple[str, float]],
    k: int = _RRF_K,
) -> dict[str, float]:
    """RRF 融合：score = sum(1 / (rank + k))，只需要排名不需要原始分数。"""
    scores: dict[str, float] = {}
    for rank, (cid, _) in enumerate(vector_ranking):
        scores[cid] = scores.get(cid, 0) + 1.0 / (rank + 1 + k)
    for rank, (cid, _) in enumerate(bm25_ranking):
        scores[cid] = scores.get(cid, 0) + 1.0 / (rank + 1 + k)
    return scores


_PERMISSION_LEVELS = {
    "knowledge:read": 0,
    "knowledge:internal": 1,
    "knowledge:restricted": 2,
}


class KnowledgeIndex:
    def __init__(self) -> None:
        self._embedding_client: EmbeddingClient | None = None
        self._vector_index: VectorIndex | None = None

    def _get_embedding_client(self) -> EmbeddingClient:
        if self._embedding_client is None:
            self._embedding_client = EmbeddingClient()
            self._embedding_client.ensure_loaded()
        return self._embedding_client

    def search(
        self,
        query: str,
        user_permissions: list[str],
        top_k: int = 3,
    ) -> dict[str, Any]:
        with database.connect() as conn:
            database.init_db(conn)
            rows = conn.execute(
                """
                SELECT id, doc_id, source_path, title, permission, content, embedding_json
                FROM knowledge_chunks
                """
            ).fetchall()

        chunks = [dict(row) for row in rows]
        if not chunks:
            return {"answer": "", "citations": [], "filtered_doc_ids": []}

        # ---- 增量构建向量索引 ----
        emb_client = self._get_embedding_client()
        has_vectors = emb_client.available and all(c.get("embedding_json") for c in chunks)

        if emb_client.available and not has_vectors:
            db_path = database.get_db_path()
            self._vector_index = VectorIndex(emb_client, db_path)
            self._vector_index.build_if_needed(chunks)
            # 重新读取（build_if_needed 已写入 DB）
            with database.connect() as conn:
                rows = conn.execute(
                    "SELECT id, doc_id, source_path, title, permission, content, embedding_json FROM knowledge_chunks"
                ).fetchall()
            chunks = [dict(row) for row in rows]

        # ---- BM25 评分 ----
        q_tokens = tokenize(query)
        doc_bm25: list[tuple[str, float]] = []
        df: Counter = Counter()
        doc_entries: list[tuple[Counter, int]] = []
        for chunk in chunks:
            d_tokens = tokenize(chunk["content"])
            doc_tf = Counter(d_tokens)
            doc_entries.append((doc_tf, len(d_tokens)))
            for t in doc_tf:
                df[t] += 1

        n_docs = len(doc_entries) or 1
        avg_dl = sum(dl for _, dl in doc_entries) / n_docs
        idf = {
            t: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1)
            for t, freq in df.items()
        }

        for (doc_tf, doc_len), chunk in zip(doc_entries, chunks):
            score = _bm25_score(q_tokens, doc_tf, doc_len, avg_dl, idf)
            doc_bm25.append((chunk["id"], score))

        doc_bm25.sort(key=lambda x: x[1], reverse=True)

        # ---- 向量检索 ----
        doc_vector: list[tuple[str, float]] = []
        if has_vectors:
            vi = VectorIndex(emb_client, database.get_db_path())
            matrix = vi.load_vectors(chunks)
            if matrix is not None:
                q_vec = emb_client.embed([query])[0]
                # 余弦相似度（向量已归一化）
                similarities = matrix @ q_vec
                ranked = np.argsort(-similarities)
                doc_vector = [(chunks[i]["id"], float(similarities[i])) for i in ranked]

        # ---- RRF 融合 ----
        if doc_vector:
            fused = _rrf_fuse(doc_vector, doc_bm25)
        else:
            # 向量不可用，纯 BM25
            fused = {cid: 1.0 / (rank + 1) for rank, (cid, _) in enumerate(doc_bm25)}

        # 按 RRF 分数排序
        sorted_ids = sorted(fused, key=fused.get, reverse=True)

        # ---- 权限过滤 ----
        chunk_map = {c["id"]: c for c in chunks}
        user_max_level = max(
            (_PERMISSION_LEVELS.get(p, 0) for p in user_permissions),
            default=0,
        )

        filtered_doc_ids: set[str] = set()
        visible: list[dict[str, str]] = []
        for cid in sorted_ids:
            chunk = chunk_map[cid]
            chunk_level = _PERMISSION_LEVELS.get(chunk["permission"], 0)
            if chunk_level > user_max_level:
                filtered_doc_ids.add(chunk["doc_id"])
            else:
                visible.append(chunk)

        # ---- 构建 citations + answer ----
        top_chunks = visible[:top_k]
        citations = [
            {
                "doc_id": c["doc_id"],
                "title": c["title"],
                "source_path": c["source_path"],
                "chunk_id": c["id"],
            }
            for c in top_chunks
        ]

        answer_parts = [c["content"] for c in top_chunks]
        answer = "\n\n".join(answer_parts) if answer_parts else ""

        return {
            "answer": answer,
            "citations": citations,
            "filtered_doc_ids": sorted(filtered_doc_ids),
        }
