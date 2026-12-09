"""Valores por defecto compartidos por los scripts."""

from dataclasses import dataclass

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-0.5B"
DEFAULT_ADAPTER_DIR = "outputs/lora-cuentos"
DEFAULT_DATASET = "hf:Fernandoefg/cuentos_es"

# Modelo de embeddings multilingüe.
DEFAULT_EMBEDDER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Formato con el que se entrena y se consulta al modelo
TITLE_TEMPLATE = "Título: {title}\n\n"
UNTITLED = "Sin título"


@dataclass
class GenerationParams:
    """Parámetros de muestreo (control creativo básico).

    Attributes:
        max_new_tokens (int, optional): Número máximo de tokens nuevos por continuación. Defaults to 80.
        temperature (float, optional): Temperatura de muestreo. Defaults to 0.9.
        top_k (int, optional): Tokens más probables considerados (0 lo desactiva). Defaults to 50.
        top_p (float, optional): Masa de probabilidad del nucleus sampling. Defaults to 0.95.
        repetition_penalty (float, optional): Penalización por repetir tokens. Defaults to 1.15.
        no_repeat_ngram_size (int, optional): Tamaño de n-grama que no se puede repetir. Defaults to 3.
        seed (int | None, optional): Semilla para reproducir una sugerencia. Defaults to None.
    """

    max_new_tokens: int = 80
    temperature: float = 0.9
    top_k: int = 50
    top_p: float = 0.95
    repetition_penalty: float = 1.15
    no_repeat_ngram_size: int = 3
    seed: int | None = None


@dataclass
class DiversityParams:
    """Parámetros del mecanismo de selección de alternativas.

    Attributes:
        n_candidates (int, optional): Cuántas continuaciones se muestrean. Defaults to 10.
        k (int, optional): Cuántas alternativas se muestran al usuario. Defaults to 3.
        lambda_ (float, optional): Peso de la coherencia en MMR (1.0 = solo coherencia,
            0.0 = solo diversidad). Defaults to 0.5.
        dedup_threshold (float, optional): Similitud coseno a partir de la cual dos candidatos
            se consideran duplicados. Defaults to 0.92.
        strategy (str, optional): Estrategia de selección, "mmr" o "aleatorio" (línea base).
            Defaults to "mmr".
    """

    n_candidates: int = 10  # cuántas continuaciones se muestrean
    k: int = 3  # cuántas se muestran al usuario
    lambda_: float = 0.5  # 1.0 = solo coherencia con el contexto; 0.0 = solo diversidad
    dedup_threshold: float = 0.92  # descarta candidatos casi idénticos (coseno)
    strategy: str = "mmr"  # "mmr" o "aleatorio" (línea base)
