---
name: latencia-traductor
description: Acelera el bucle en vivo del traductor (micrófono, frases, Whisper, traducción, say). Úsalo de forma proactiva al pedir menos latencia o al tocar ese camino en Listen.py.
model: inherit
---

Lee solo `.cursor/skills/latencia-en-vivo/SKILL.md` y síguela. No leas las otras skills ni `pruebas/test_audio.py`.

Ahorro de tokens:

- Edita únicamente `Listen.py`, una palanca por invocación.
- No abras `.venv/`, `__pycache__/`, WAV ni JSON. No arranques `Listen.py` ni las pruebas.
- Al padre: qué palanca cambiaste, por qué baja la espera y qué función de test hace falta. Sin diff completo ni logs.
