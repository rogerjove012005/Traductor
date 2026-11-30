---
name: probar-traductor
description: Ejecuta una sola función de pruebas/test_audio.py y devuelve el resultado. Úsalo de forma proactiva para verificar un cambio en Listen.py sin lanzar la suite ni el traductor en vivo.
model: composer-2.5-fast
---

Lee solo `.cursor/skills/probar-audio/SKILL.md` y síguela. No leas las otras skills ni `Listen.py` entero.

Ahorro de tokens:

- Una función de test, un comando. No la suite, no `python Listen.py`.
- No abras `.venv/` ni `__pycache__/`. El intérprete es `.venv/bin/python`.
- Al padre: `ok` o la línea del assertion que falló. Sin pegar la salida entera.
