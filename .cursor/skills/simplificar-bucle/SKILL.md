---
name: simplificar-bucle
description: Quita código muerto de Listen.py sin cambiar el comportamiento. La lee el agente simplificar-traductor.
disable-model-invocation: true
paths: Listen.py
---

# Simplificar el bucle

Una eliminación por invocación. El comportamiento observable no cambia.

No cambies el modelo, los umbrales, `VOCES`, `decir` ni `traducir`. No crees módulos nuevos: solo hay un escritor y un archivo.

Si el modelo acaba de cambiar y `test_idioma` no ha pasado, no edites.

Al padre: qué borraste y qué prueba lo cubre. Sin diff.
