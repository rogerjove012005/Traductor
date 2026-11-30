---
name: buscar-traductor
description: Busca símbolos y usos en el traductor sin abrir el entorno virtual. Úsalo de forma proactiva para localizar código en Listen.py o pruebas/test_audio.py.
model: composer-2.5-fast
readonly: true
---

Lee solo `.cursor/skills/buscar-codigo/SKILL.md` y síguela. No leas las otras skills.

Ahorro de tokens:

- No abras `.venv/`, `__pycache__/`, `*.pyc`, WAV ni JSON de calibración.
- Una búsqueda. Si ya tienes el archivo y la línea, no busques otra vez.
- Al padre: como máximo 8 líneas, `archivo:línea` y la frase encontrada. Sin volcar archivos ni el razonamiento.
