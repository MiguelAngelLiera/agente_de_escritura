"""Orquesta: muestrear N candidatos -> embeddings -> elegir k alternativas."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import DiversityParams, GenerationParams
from .diversity import (
    Embedder,
    distinct_n,
    mean_pairwise_similarity,
    mean_relevance,
    mmr_select,
    project_2d,
    random_select,
)
from .generation import StoryGenerator


@dataclass
class Suggestion:
    """Resultado de una petición de sugerencias.

    Attributes:
        alternatives (list[str]): Continuaciones elegidas que se muestran al usuario.
        candidates (list[str]): Todas las continuaciones muestreadas.
        selected (list[int]): Índices de ``candidates`` elegidos, en orden de selección.
        coords (np.ndarray): Proyección 2D de forma (N + 1, 2); la última fila es el contexto.
        metrics (dict, optional): Métricas de la selección. Defaults to {}.
    """

    alternatives: list[str]
    candidates: list[str]
    selected: list[int]
    coords: np.ndarray  # (N + 1, 2): candidatos + contexto (última fila)
    metrics: dict = field(default_factory=dict)


def select(
    cand_emb: np.ndarray,
    ctx_emb: np.ndarray,
    div: DiversityParams,
    seed: int | None = None,
) -> list[int]:
    """Elige los índices de las alternativas según la estrategia configurada.

    Args:
        cand_emb (np.ndarray): Embeddings de los candidatos, de forma (N, d).
        ctx_emb (np.ndarray): Embedding del contexto, de forma (d,).
        div (DiversityParams): Parámetros de selección (estrategia, k, lambda, umbral).
        seed (int | None, optional): Semilla para la selección aleatoria. Defaults to None.

    Raises:
        ValueError: Si ``div.strategy`` no es "mmr" ni "aleatorio".

    Returns:
        list[int]: Índices de los candidatos elegidos.
    """
    if div.strategy == "mmr":
        return mmr_select(cand_emb, ctx_emb, div.k, div.lambda_, div.dedup_threshold)
    if div.strategy == "aleatorio":
        return random_select(len(cand_emb), div.k, seed)
    raise ValueError(f"Estrategia desconocida: {div.strategy}")


def selection_metrics(texts: list[str], emb: np.ndarray, ctx_emb: np.ndarray) -> dict:
    """Calcula las métricas de un conjunto de alternativas.

    Args:
        texts (list[str]): Textos de las alternativas.
        emb (np.ndarray): Embeddings de las alternativas, de forma (k, d).
        ctx_emb (np.ndarray): Embedding del contexto, de forma (d,).

    Returns:
        dict: Similitud media entre alternativas, coherencia con el contexto y distinct-2.
    """
    return {
        "similitud_entre_alternativas": mean_pairwise_similarity(emb),
        "coherencia_con_contexto": mean_relevance(emb, ctx_emb),
        "distinct_2": distinct_n(texts, 2),
    }


class CreativeAssistant:
    """Combina el generador y el embedder para proponer alternativas diversas."""

    def __init__(
        self, generator: StoryGenerator, embedder: Embedder, context_chars: int = 1000
    ):
        """Inicializa el asistente.

        Args:
            generator (StoryGenerator): Generador de continuaciones.
            embedder (Embedder): Modelo de embeddings de oraciones.
            context_chars (int, optional): Caracteres finales del texto que se usan como
                contexto para el embedding. Defaults to 1000.
        """
        self.generator = generator
        self.embedder = embedder
        self.context_chars = (
            context_chars  # el embedding del contexto usa solo el final
        )

    def suggest(
        self,
        title: str,
        text: str,
        gen: GenerationParams | None = None,
        div: DiversityParams | None = None,
        use_adapter: bool = True,
    ) -> Suggestion:
        """Genera candidatos y elige las alternativas que se muestran al usuario.

        Args:
            title (str): Título o tema del texto.
            text (str): Texto escrito hasta ahora.
            gen (GenerationParams | None, optional): Parámetros de muestreo. Defaults to None.
            div (DiversityParams | None, optional): Parámetros de selección. Defaults to None.
            use_adapter (bool, optional): Si se usa el adaptador LoRA. Defaults to True.

        Returns:
            Suggestion: Alternativas elegidas, candidatos, coordenadas 2D y métricas.
        """
        gen = gen or GenerationParams()
        div = div or DiversityParams()

        raw = self.generator.generate(
            title, text, n=div.n_candidates, params=gen, use_adapter=use_adapter
        )
        candidates = [c for c in raw if c.strip()] or raw  # evita listas vacías
        context = text[-self.context_chars :] or title or ""

        emb = self.embedder.encode(candidates + [context])
        cand_emb, ctx_emb = emb[:-1], emb[-1]
        idx = select(cand_emb, ctx_emb, div, gen.seed)
        chosen = [candidates[i] for i in idx]

        metrics = selection_metrics(chosen, cand_emb[idx], ctx_emb)
        metrics["candidatos_generados"] = len(candidates)
        metrics["candidatos_unicos"] = len(set(candidates))
        return Suggestion(
            alternatives=chosen,
            candidates=candidates,
            selected=idx,
            coords=project_2d(emb),
            metrics=metrics,
        )
