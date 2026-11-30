---
name: trabajar-traductor
description: Reparte el trabajo del traductor en vivo entre agentes y evita cargar contexto de más. Úsala al editar, buscar o probar Listen.py, pruebas/test_audio.py, el micrófono, Whisper o la traducción.
---

# Trabajar en el traductor

No leas las otras skills. Un solo agente escribe `Listen.py` cada vez. Buscar puede ir en paralelo. Probar va después, una función. Tras cada resultado, elige la siguiente fila. No abras `Listen.py` para decidir.

| Tarea | Agente |
|-------|--------|
| Buscar en el código | `buscar-traductor` |
| Cola, `Frases`, `beam_size`, orden de `guardar` | `latencia-traductor` |
| Modelo y `transcribir` | `precision-traductor` |
| Borrar código muerto, sin cambiar comportamiento | `simplificar-traductor` |
| Ejecutar una prueba | `probar-traductor` |

Código útil: `Listen.py`, `pruebas/test_audio.py`, `requirements.txt`. No abras `.venv/`, `__pycache__/`, `*.pyc` ni WAV. No lances `python Listen.py`.
