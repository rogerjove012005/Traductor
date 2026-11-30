---
name: probar-audio
description: Qué función de pruebas/test_audio.py ejecutar tras un cambio en el traductor. La lee el agente probar-traductor.
disable-model-invocation: true
paths: pruebas/test_audio.py,Listen.py
---

# Probar el audio

Intérprete: `.venv/bin/python` en la raíz del proyecto. No ejecutes `pruebas/test_audio.py` entero ni `Listen.py`.

| Cambio | Función |
|--------|---------|
| `Frases`, `umbrales` | `test_segmentar` |
| `transcribir`, silencio | `test_reconocer_y_callar` |
| Idioma | `test_idioma` |
| `traducir` | `test_traducir` y `test_integracion` |
| Micro, `grabar`, `decir` | `test_micro_y_reproduccion` |
| WAV o micro ausente | `test_errores` |

```bash
.venv/bin/python -c "from pruebas import test_audio; test_audio.test_segmentar()"
```

`test_segmentar` y `test_reconocer_y_callar` necesitan `/tmp/entrada.wav` y `/tmp/mic_diag.wav`. La entrada, si falta: `test_audio.wav_de('Montse', 'Això és una entrada de tres.', test_audio.ENTRADA)`. El ruido no lo genera el script.
