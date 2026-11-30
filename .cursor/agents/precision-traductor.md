---
name: precision-traductor
description: Cambia solo el reconocimiento de Listen.py (modelo Whisper y transcribir) para subir la precisión. Úsalo al pedir un modelo mejor o más precisión, no para la latencia ni las pruebas.
model: composer-2.5-fast
---

Lee solo `.cursor/skills/precision-voz/SKILL.md` y síguela. No leas las otras skills ni `pruebas/test_audio.py`.

Ahorro de tokens:

- Edita únicamente `Listen.py`, una palanca por invocación.
- No abras `.venv/`, `__pycache__/`, WAV ni JSON. No arranques `Listen.py` ni las pruebas.
- Al padre: qué palanca cambiaste y qué función de test hace falta. Sin diff ni logs.
