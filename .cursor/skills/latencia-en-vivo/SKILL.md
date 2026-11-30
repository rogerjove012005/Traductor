---
name: latencia-en-vivo
description: Latencia del bucle en vivo de Listen.py. La lee el agente latencia-traductor.
disable-model-invocation: true
paths: Listen.py
---

# Latencia en vivo

Callback `al_llegar`: a mono, a 16 kHz, `put_nowait`. Sin Whisper, red ni disco. Cola 400: si se llena, sale el bloque viejo.

Orden en el hilo principal: `Frases` → `guardar` → `transcribir` → `traducir` (`WEB`, 8 s) → `say` → `sleep(0.2)` → `vaciar`. Un solo `WhisperModel` por proceso: MPS `float16`, si falla CPU `int8`. `condition_on_previous_text=False`. El nombre del modelo no se toca aquí.

Palancas, de una en una: bajar `beam_size` (ahora 5); bajar `bajos` (45, ~0,9 s) solo si la frase sigue entera; mover `guardar` a después de transcribir. No cambies el modelo, `ALTURA_VOZ` (220) ni `SUELO_VOZ` (150). No metas otro VAD, no remuestrees en el callback y no quites `vaciar`.
