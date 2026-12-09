"""Control de diversidad: embeddings, selección MMR y métricas.

Idea: muestreamos N continuaciones y las proyectamos a un espacio latente semántico
(embeddings de oraciones). Ahí elegimos k alternativas con *Maximal Marginal
Relevance* (Carbonell & Goldstein, 1998):

    MMR(c) = lambda * sim(c, contexto) - (1 - lambda) * max_{s in S} sim(c, s)

El primer término premia que la continuación sea coherente con lo escrito; el
segundo castiga que se parezca a las alternativas ya elegidas.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

import numpy as np

from .config import DEFAULT_EMBEDDER


class Embedder:
    """Envoltorio mínimo sobre sentence-transformers (vectores normalizados L2)."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDER, device: str | None = None):
        """Carga el modelo de embeddings.

        Args:
            model_name (str, optional): Nombre del modelo de sentence-transformers.
                Defaults to DEFAULT_EMBEDDER.
            device (str | None, optional): Dispositivo ("cuda", "cpu"); None elige
                automáticamente. Defaults to None.
        """
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Codifica textos como vectores normalizados.

        Args:
            texts (Sequence[str]): Textos a codificar.

        Returns:
            np.ndarray: Embeddings float32 de forma (len(texts), d) con norma L2 igual a 1.
        """
        emb = self.model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return emb.astype(np.float32)


# selección


def cosine_matrix(a: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """Calcula la similitud coseno entre las filas de dos matrices.

    Asume filas normalizadas, pero vuelve a normalizar por seguridad.

    Args:
        a (np.ndarray): Matriz de forma (n, d).
        b (np.ndarray | None, optional): Matriz de forma (m, d); si es None se usa ``a``.
            Defaults to None.

    Returns:
        np.ndarray: Matriz de similitudes de forma (n, m).
    """
    a = a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)
    b = (
        a
        if b is None
        else b / np.clip(np.linalg.norm(b, axis=1, keepdims=True), 1e-12, None)
    )
    return a @ b.T


def deduplicate(emb: np.ndarray, threshold: float) -> list[int]:
    """Elimina candidatos casi idénticos a uno anterior.

    Args:
        emb (np.ndarray): Embeddings de los candidatos, de forma (N, d).
        threshold (float): Similitud coseno a partir de la cual un candidato se descarta.

    Returns:
        list[int]: Índices de los candidatos que se conservan, en su orden original.
    """
    sim = cosine_matrix(emb)
    keep: list[int] = []
    for i in range(len(emb)):
        if all(sim[i, j] < threshold for j in keep):
            keep.append(i)
    return keep


def mmr_select(
    cand_emb: np.ndarray,
    query_emb: np.ndarray,
    k: int,
    lambda_: float = 0.5,
    dedup_threshold: float | None = 0.92,
) -> list[int]:
    """Selecciona k candidatos con Maximal Marginal Relevance.

    Args:
        cand_emb (np.ndarray): Embeddings de las continuaciones candidatas, de forma (N, d).
        query_emb (np.ndarray): Embedding del contexto (lo que ya escribió el usuario),
            de forma (d,) o (1, d).
        k (int): Número de candidatos a elegir.
        lambda_ (float, optional): Peso de la coherencia frente a la diversidad. Defaults to 0.5.
        dedup_threshold (float | None, optional): Umbral de deduplicación previa; None la
            desactiva. Defaults to 0.92.

    Returns:
        list[int]: Índices elegidos en orden de selección (como máximo k).
    """
    if len(cand_emb) == 0:
        return []
    pool = (
        deduplicate(cand_emb, dedup_threshold)
        if dedup_threshold
        else list(range(len(cand_emb)))
    )
    relevance = cosine_matrix(cand_emb, query_emb.reshape(1, -1))[:, 0]
    sim = cosine_matrix(cand_emb)

    selected: list[int] = []
    while pool and len(selected) < k:
        if not selected:
            best = max(pool, key=lambda i: relevance[i])
        else:
            best = max(
                pool,
                key=lambda i: (
                    lambda_ * relevance[i]
                    - (1 - lambda_) * max(sim[i, j] for j in selected)
                ),
            )
        selected.append(best)
        pool.remove(best)
    return selected


def random_select(n: int, k: int, seed: int | None = None) -> list[int]:
    """Elige k candidatos al azar (línea base).

    Equivale a mostrar las primeras k muestras sin filtrar.

    Args:
        n (int): Número total de candidatos.
        k (int): Número de candidatos a elegir.
        seed (int | None, optional): Semilla del generador aleatorio. Defaults to None.

    Returns:
        list[int]: Índices elegidos.
    """
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    return idx[:k]


# métricas


def mean_pairwise_similarity(emb: np.ndarray) -> float:
    """Calcula la similitud coseno media entre todos los pares.

    Args:
        emb (np.ndarray): Embeddings de las alternativas, de forma (k, d).

    Returns:
        float: Similitud media (menor = alternativas más distintas); NaN si hay menos de 2.
    """
    if len(emb) < 2:
        return float("nan")
    sim = cosine_matrix(emb)
    iu = np.triu_indices(len(emb), k=1)
    return float(sim[iu].mean())


def mean_relevance(emb: np.ndarray, query_emb: np.ndarray) -> float:
    """Calcula la similitud media con el contexto (proxy de coherencia temática).

    Args:
        emb (np.ndarray): Embeddings de las alternativas, de forma (k, d).
        query_emb (np.ndarray): Embedding del contexto, de forma (d,) o (1, d).

    Returns:
        float: Similitud coseno media; NaN si no hay alternativas.
    """
    if len(emb) == 0:
        return float("nan")
    return float(cosine_matrix(emb, query_emb.reshape(1, -1)).mean())


def distinct_n(texts: Sequence[str], n: int = 2) -> float:
    """Calcula la proporción de n-gramas únicos sobre el total (Li et al., 2016).

    Args:
        texts (Sequence[str]): Textos a evaluar.
        n (int, optional): Tamaño del n-grama. Defaults to 2.

    Returns:
        float: Proporción entre 0 y 1; 0.0 si no hay n-gramas.
    """
    total, unique = 0, set()
    for t in texts:
        toks = t.lower().split()
        grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
        total += len(grams)
        unique.update(grams)
    return unique.__len__() / total if total else 0.0


def project_2d(emb: np.ndarray) -> np.ndarray:
    """Proyecta los embeddings a 2D con PCA para visualizar el espacio latente.

    Args:
        emb (np.ndarray): Embeddings de forma (n, d).

    Returns:
        np.ndarray: Coordenadas de forma (n, 2).
    """
    if len(emb) == 1:
        return np.zeros((1, 2), dtype=np.float32)
    centered = emb - emb.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vt[:2].T
    if coords.shape[1] == 1:
        coords = np.hstack([coords, np.zeros_like(coords)])
    return coords
