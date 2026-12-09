"""Asistente de escritura creativa con control de diversidad.

Módulos:
    data       - carga y limpieza del corpus de cuentos.
    generation - generación de continuaciones con un LLM (+ adaptador LoRA opcional).
    diversity  - embeddings, selección MMR y métricas de diversidad.
    pipeline   - orquesta generación + selección para la interfaz.
"""

__version__ = "0.1.0"
