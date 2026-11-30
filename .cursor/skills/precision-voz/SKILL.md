---
name: precision-voz
description: Precisión del reconocimiento en Listen.py. La lee el agente precision-traductor.
disable-model-invocation: true
paths: Listen.py
---

# Precisión de la voz

Ámbito: `cargar_reconocedor`, `transcribir`, `valido`, `idioma_fiable`. Una palanca.

Modelo: `base` en faster-whisper. Ya está en disco (145 MB) y el bucle en vivo arranca sin descarga. MPS `float16`; si falla, CPU `int8`. No pongas `large-v3-turbo` ni otro paquete: el catalán (`ca`, voz Montse) sigue en el mismo `WhisperModel`.

No toques `Frases`, umbrales, `traducir`, `decir` ni `VOCES`. No trocees el archivo.

Al padre: la palanca y la prueba (`test_idioma` o `test_reconocer_y_callar`). Sin diff.
