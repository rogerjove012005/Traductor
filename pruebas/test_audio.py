import subprocess
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import sounddevice as sd
import Listen

ENTRADA = Path("/tmp/entrada.wav")
RUIDO = Path("/tmp/mic_diag.wav")
ESPAÑOL = Path("/tmp/prueba_es.wav")

def wav_de(voz: str, texto: str, ruta: Path) -> None:
    if ruta.exists() and ruta.stat().st_size > 1000:
        return
    aiff = ruta.with_suffix(".aiff")
    subprocess.run(["say", "-v", voz, "-o", str(aiff), texto], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", str(aiff), str(ruta)], check=True)

def leer(ruta: Path) -> np.ndarray:
    with wave.open(str(ruta)) as archivo:
        return np.frombuffer(archivo.readframes(archivo.getnframes()), dtype=np.int16).copy()

def frases_de(audio: np.ndarray, alto: float, bajo: float) -> list[np.ndarray]:
    oido = Listen.Frases(alto, bajo)
    salidas = []
    for i in range(0, len(audio) // 320 * 320, 320):
        frase = oido.meter(np.ascontiguousarray(audio[i : i + 320]))
        if frase is not None:
            salidas.append(frase)
    return salidas

def test_segmentar():
    ruido = leer(RUIDO)
    alto, bajo = Listen.umbrales(ruido[: Listen.HZ // 2])
    assert frases_de(ruido, alto, bajo) == []
    voz = leer(ENTRADA)
    n = min(len(voz), len(ruido))
    pico = max(1, int(np.max(np.abs(voz[:n]))))
    lejos = np.clip(voz[:n].astype("float32") * (800 / pico) + ruido[:n].astype("float32"), -32767, 32767).astype("int16")
    cola = np.concatenate([lejos, ruido[: int(Listen.HZ * 1.5)]])
    encontradas = frases_de(cola, alto, bajo)
    assert len(encontradas) == 1, len(encontradas)
    assert len(encontradas[0]) > Listen.HZ // 2

def test_reconocer_y_callar():
    modelo = Listen.cargar_reconocedor()
    voz = leer(ENTRADA)
    texto, idioma, prob = Listen.transcribir(modelo, voz, "ca")
    assert "entrada" in texto.lower(), texto
    assert "3" in texto or "tres" in texto.lower(), texto
    assert idioma == "ca" and prob >= 0.6
    ruido = leer(RUIDO)
    vacio, _, _ = Listen.transcribir(modelo, ruido, "ca")
    assert vacio == "", vacio
    silencio, _, _ = Listen.transcribir(modelo, np.zeros(Listen.HZ, dtype="int16"), "ca")
    assert silencio == ""
    nada, _, _ = Listen.transcribir(modelo, np.zeros(0, dtype="int16"), "ca")
    assert nada == ""
    n = min(len(voz), len(ruido))
    pico = max(1, int(np.max(np.abs(voz[:n]))))
    lejos = np.clip(voz[:n].astype("float32") * (800 / pico) + ruido[:n].astype("float32"), -32767, 32767).astype("int16")
    bajo, _, _ = Listen.transcribir(modelo, lejos, "ca")
    assert "entrada" in bajo.lower(), bajo

def test_idioma():
    wav_de("Mónica", "Hola, esto es una prueba de voz en español.", ESPAÑOL)
    modelo = Listen.cargar_reconocedor()
    texto, idioma, prob = Listen.transcribir(modelo, leer(ESPAÑOL), "es")
    assert idioma == "es" and prob >= 0.6, (idioma, prob, texto)
    assert "prueba" in texto.lower() or "hola" in texto.lower(), texto
    auto_texto, auto_idioma, auto_prob = Listen.transcribir(modelo, leer(ESPAÑOL), None)
    assert auto_idioma == "es" and auto_prob >= 0.6, (auto_idioma, auto_prob, auto_texto)
    _, _, ca_prob = Listen.transcribir(modelo, leer(ENTRADA), None)
    assert Listen.idioma_fiable(True, ca_prob)
    assert Listen.idioma_fiable(False, 0.4) is False

def test_traducir():
    salida = Listen.traducir("Això és una entrada de tres", "ca", "it")
    assert salida.lower().startswith("questa") and "tre" in salida.lower(), salida

def test_integracion():
    modelo = Listen.cargar_reconocedor()
    texto, idioma, prob = Listen.transcribir(modelo, leer(ENTRADA), "ca")
    assert Listen.valido(texto) and prob >= 0.6
    salida = Listen.traducir(texto, idioma, "it")
    assert Listen.valido(salida)
    assert salida != texto

def test_micro_y_reproduccion():
    info = sd.query_devices(kind="input")
    assert info["max_input_channels"] >= 1
    bloques = __import__("queue").Queue()
    with Listen.abrir_micro(bloques):
        audio = Listen.grabar(bloques, 1)
    ruta = Path("/tmp/traductor_test_micro.wav")
    Listen.guardar(ruta, audio)
    assert ruta.stat().st_size > 44
    pico, rms, _ = Listen.niveles(audio)
    assert len(audio) > Listen.HZ // 2 and pico > 0 and rms > 5, (pico, rms)
    salida = sd.query_devices(kind="output")
    assert salida["max_output_channels"] >= 1
    tono = (np.sin(2 * np.pi * 440 * np.arange(int(0.15 * 16000)) / 16000) * 2000).astype("int16")
    sd.play(tono, 16000)
    sd.wait()
    dicho = Path("/tmp/traductor_say.aiff")
    subprocess.run(["say", "-v", "Alice", "-o", str(dicho), "ciao"], check=True)
    assert dicho.stat().st_size > 100

def test_errores():
    assert not Listen.valido("")
    assert not Listen.valido("...")
    assert not Listen.valido("3")
    assert Listen.valido("No")
    try:
        Listen.cargar_wav(Path("/tmp/no_existe_traductor.wav"))
        raise AssertionError("debía fallar")
    except FileNotFoundError:
        pass
    roto = Path("/tmp/traductor_roto.wav")
    roto.write_bytes(b"esto no es un wav")
    try:
        Listen.cargar_wav(roto)
        raise AssertionError("debía fallar")
    except (wave.Error, EOFError, ValueError):
        pass
    original = sd.query_devices
    def sin_entrada(*args, **kwargs):
        raise sd.PortAudioError("Error querying device -1")
    sd.query_devices = sin_entrada
    try:
        Listen.abrir_micro(__import__("queue").Queue())
        raise AssertionError("debía fallar")
    except SystemExit as error:
        assert "micrófono" in str(error).lower()
    finally:
        sd.query_devices = original

if __name__ == "__main__":
    wav_de("Montse", "Això és una entrada de tres.", ENTRADA)
    test_segmentar()
    print("segmentar ok")
    test_errores()
    print("errores ok")
    test_micro_y_reproduccion()
    print("micro ok")
    test_reconocer_y_callar()
    print("reconocer ok")
    test_idioma()
    print("idioma ok")
    test_traducir()
    print("traducir ok")
    test_integracion()
    print("integracion ok")
