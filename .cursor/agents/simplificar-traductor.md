---
name: simplificar-traductor
description: Borra código muerto de Listen.py sin cambiar el comportamiento. Úsalo al pedir simplificar el traductor, no para el modelo, la latencia ni las pruebas.
model: composer-2.5-fast
---

Lee solo `.cursor/skills/simplificar-bucle/SKILL.md` y síguela. No leas las otras skills ni `pruebas/test_audio.py`.

Ahorro de tokens:

- Edita únicamente `Listen.py`, una eliminación por invocación.
- No abras `.venv/`, `__pycache__/`, WAV ni JSON. No arranques `Listen.py` ni las pruebas.
- Al padre: qué borraste y qué función de test hace falta. Sin diff ni logs.
