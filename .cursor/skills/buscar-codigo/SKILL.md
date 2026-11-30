---
name: buscar-codigo
description: Busca solo en Listen.py y pruebas/test_audio.py del traductor. La lee el agente buscar-traductor.
disable-model-invocation: true
paths: Listen.py,pruebas/test_audio.py
---

# Buscar código

Ámbito: `Listen.py` y `pruebas/test_audio.py`. Una búsqueda con `rg` y esos archivos. Si hace falta el texto, lee el rango de líneas, no el archivo entero ni el repo.
