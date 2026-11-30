import logging
import os
import queue
import subprocess
import time
import wave
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"

import numpy as np
import requests
import sounddevice as sd
from faster_whisper import WhisperModel

HZ = 16000
COLORES = ["\033[96m", "\033[93m", "\033[95m", "\033[92m", "\033[91m", "\033[94m"]
VOCES = {"es": "Mónica", "ca": "Montse", "it": "Alice", "en": "Samantha", "fr": "Thomas"}
WEB = requests.Session()
log = logging.getLogger("traductor")
ALTURA_VOZ = 220.0
SUELO_VOZ = 150.0

def pedir(pregunta: str) -> str:
    texto = input(pregunta).strip().lower()
    if texto in ("ca", "cat", "catalan", "català"):
        return "ca"
    if texto in ("auto", "automatico", "automático", "detectar"):
        return "auto"
    return "en" if texto in ("en-us", "en_us") else texto
def traducir(texto: str, origen: str, destino: str) -> str:
    if origen == destino:
        return texto
    r = WEB.get("https://clients5.google.com/translate_a/t", params={"client": "dict-chrome-ex", "sl": origen, "tl": destino, "dt": "t", "q": texto}, timeout=8)
    r.raise_for_status()
    trozo = r.json()[0]
    return trozo if isinstance(trozo, str) else "".join(p[0] for p in trozo if p and p[0])
def a_16k(bloque: np.ndarray, origen: int) -> np.ndarray:
    if origen == HZ or len(bloque) == 0:
        return bloque
    destino = max(1, int(round(len(bloque) * HZ / origen)))
    eje = np.linspace(0, 1, len(bloque), endpoint=False)
    return np.interp(np.linspace(0, 1, destino, endpoint=False), eje, bloque.astype("float32")).astype("int16")
def abrir_micro(salida: queue.Queue[np.ndarray]) -> sd.InputStream:
    try:
        info = sd.query_devices(kind="input")
    except sd.PortAudioError as error:
        raise SystemExit(f"No hay micrófono disponible: {error}") from error
    nativo = int(info["default_samplerate"])
    log.info("Micrófono: %s", info["name"])

    def flujo(velocidad: int) -> sd.InputStream:
        def al_llegar(indata, frames, tiempo, estado) -> None:
            if estado:
                log.warning("Audio: %s", estado)
            bloque = np.asarray(indata)
            bloque = bloque.mean(axis=1) if bloque.ndim == 2 and bloque.shape[1] > 1 else bloque.reshape(-1)
            bloque = np.ascontiguousarray(a_16k(bloque, velocidad), dtype="int16")
            try:
                salida.put_nowait(bloque)
            except queue.Full:
                log.warning("El proceso va más lento que el micrófono; se descarta audio antiguo")
                try:
                    salida.get_nowait()
                    salida.put_nowait(bloque)
                except queue.Empty:
                    pass
        muestras = 320 if velocidad == HZ else max(1, int(velocidad * 0.02))
        return sd.InputStream(samplerate=velocidad, channels=1, dtype="int16", blocksize=muestras, callback=al_llegar)

    try:
        return flujo(HZ)
    except sd.PortAudioError as error:
        if nativo == HZ:
            raise SystemExit(f"No se pudo abrir el micrófono: {error}") from error
        log.warning("16 kHz no disponible (%s). Escucho a %s Hz.", error, nativo)
        try:
            return flujo(nativo)
        except sd.PortAudioError as otro:
            raise SystemExit(f"No se pudo abrir el micrófono: {otro}") from otro
def tono(muestras: np.ndarray):
    if len(muestras) < 3200:
        return None
    senal = muestras.astype("float32")
    n = len(senal) // 320
    bloques = senal[: n * 320].reshape(n, 320)
    ancho = min(15, n)
    inicio = int(np.argmax(np.convolve(np.sqrt(np.mean(bloques ** 2, axis=1)), np.ones(ancho), mode="valid")))
    trozo = senal[inicio * 320 : (inicio + ancho) * 320]
    trozo -= trozo.mean()
    if np.max(np.abs(trozo)) < 200:
        return None
    espectro = np.fft.rfft(trozo, n=len(trozo) * 2)
    parecido = np.fft.irfft(espectro * np.conjugate(espectro))[: len(trozo)]
    desde, hasta = HZ // 400, min(HZ // 70, len(parecido) - 1)
    if parecido[0] <= 0 or hasta <= desde:
        return None
    periodo = desde + int(np.argmax(parecido[desde:hasta]))
    if parecido[periodo] < 0.3 * parecido[0]:
        return None
    return float(HZ / periodo)
def hablante(frecuencia, voces: list) -> int | None:
    if not frecuencia:
        return None
    for i, voz in enumerate(voces):
        if abs(12 * np.log2(frecuencia / voz)) < 5:
            voces[i] = voz * 0.85 + frecuencia * 0.15
            return i
    voces.append(frecuencia)
    return len(voces) - 1
def niveles(audio: np.ndarray) -> tuple[int, float, float]:
    if len(audio) == 0:
        return 0, 0.0, -120.0
    pico = int(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio.astype("float32") ** 2)))
    db = 20 * np.log10(rms / 32768) if rms else -120.0
    return pico, rms, db
def guardar(ruta: Path, audio: np.ndarray) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(ruta), "w") as archivo:
        archivo.setnchannels(1)
        archivo.setsampwidth(2)
        archivo.setframerate(HZ)
        archivo.writeframes(np.ascontiguousarray(audio, dtype="int16").tobytes())
def cargar_wav(ruta: Path) -> np.ndarray:
    with wave.open(str(ruta)) as archivo:
        if archivo.getnchannels() != 1 or archivo.getframerate() != HZ or archivo.getsampwidth() != 2:
            raise ValueError(f"El WAV tiene que ser mono, 16 kHz y 16 bits: {ruta}")
        return np.frombuffer(archivo.readframes(archivo.getnframes()), dtype=np.int16).copy()
def grabar(bloques: queue.Queue[np.ndarray], segundos: float) -> np.ndarray:
    fin = time.monotonic() + segundos
    partes = []
    while time.monotonic() < fin:
        try:
            partes.append(bloques.get(timeout=0.2))
        except queue.Empty:
            continue
    return np.concatenate(partes) if partes else np.zeros(0, dtype="int16")
def umbrales(calibracion: np.ndarray) -> tuple[float, float]:
    if len(calibracion) < 320:
        return ALTURA_VOZ, SUELO_VOZ
    ventanas = calibracion[: len(calibracion) // 320 * 320].astype("float32").reshape(-1, 320)
    rms = np.sqrt(np.mean(ventanas ** 2, axis=1))
    med, p90 = float(np.median(rms)), float(np.percentile(rms, 90))
    if med > 400:
        return ALTURA_VOZ, SUELO_VOZ
    return max(ALTURA_VOZ, p90 * 1.25), max(SUELO_VOZ, med * 1.3)
def ganancia_de(calibracion: np.ndarray) -> float:
    if len(calibracion) < 320:
        return 1.0
    ventanas = calibracion[: len(calibracion) // 320 * 320].astype("float32").reshape(-1, 320)
    p90 = float(np.percentile(np.sqrt(np.mean(ventanas ** 2, axis=1)), 90))
    if p90 < 1:
        return 1.0
    return float(min(12.0, max(1.0, 180.0 / p90)))
def amplificar(audio: np.ndarray, ganancia: float) -> np.ndarray:
    if ganancia == 1.0:
        return audio
    return np.clip(audio.astype("float32") * ganancia, -32768, 32767).astype("int16")
class Frases:
    def __init__(self, alto: float, bajo: float) -> None:
        self.alto, self.bajo = alto, bajo
        self.pre: list[np.ndarray] = []
        self.actual: list[np.ndarray] = []
        self.reciente: list[float] = []
        self.hablando = False
        self.altos = self.bajos = 0
    def meter(self, bloque: np.ndarray) -> np.ndarray | None:
        rms = float(np.sqrt(np.mean(bloque.astype("float32") ** 2)))
        self.reciente.append(rms)
        del self.reciente[:-8]
        nivel = float(np.median(self.reciente))
        if not self.hablando:
            self.pre.append(bloque)
            self.pre = self.pre[-20:]
            self.altos = self.altos + 1 if nivel >= self.alto else max(0, self.altos - 1)
            if self.altos >= 4:
                self.hablando, self.bajos, self.actual = True, 0, list(self.pre)
            return None
        self.actual.append(bloque)
        self.bajos = self.bajos + 1 if nivel < self.bajo else 0
        if self.bajos < 15 and len(self.actual) < 50 * 5:
            return None
        audio = np.concatenate(self.actual)
        self.actual, self.pre, self.hablando, self.altos, self.bajos = [], [], False, 0, 0
        return audio
def cargar_reconocedor() -> WhisperModel:
    try:
        return WhisperModel("base", device="mps", compute_type="float16")
    except Exception as error:
        log.warning("MPS no disponible (%s). Uso la CPU.", error)
        return WhisperModel("base", device="cpu", compute_type="int8")
def transcribir(modelo: WhisperModel, muestras: np.ndarray, idioma: str | None) -> tuple[str, str, float]:
    if len(muestras) < HZ // 5 or int(np.max(np.abs(muestras))) < 80:
        log.info("Audio vacío o en silencio")
        return "", "", 0.0
    segmentos, info = modelo.transcribe(muestras.astype("float32") / 32768, language=idioma, vad_filter=True, vad_parameters={"threshold": 0.35, "min_silence_duration_ms": 300, "speech_pad_ms": 400}, beam_size=3, condition_on_previous_text=False)
    partes = []
    for segmento in segmentos:
        if segmento.no_speech_prob > 0.6 or segmento.avg_logprob < -1.0:
            log.info("Descarto un fragmento poco fiable (silencio %.2f, log %.2f)", segmento.no_speech_prob, segmento.avg_logprob)
            continue
        if segmento.text.strip():
            partes.append(segmento.text.strip())
    return " ".join(partes).strip(), info.language or "", float(info.language_probability or 0)
def valido(texto: str) -> bool:
    return sum(c.isalpha() for c in texto) >= 2
def idioma_fiable(forzado: bool, probabilidad: float) -> bool:
    return forzado or probabilidad >= 0.6
def decir(texto: str, idioma: str) -> None:
    comando = ["say"]
    if idioma in VOCES:
        comando += ["-v", VOCES[idioma]]
    comando.append(texto)
    try:
        subprocess.run(comando, check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        log.warning("No se ha podido reproducir: %s", error)
def vaciar(bloques: queue.Queue[np.ndarray]) -> None:
    while True:
        try:
            bloques.get_nowait()
        except queue.Empty:
            break
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)
    origen = pedir("Hablas (en, es, ca, it, auto...): ")
    destino = pedir("Traducir a (en, es, ca, it...): ")
    print("Cargando... Ctrl+C para parar.")
    modelo = cargar_reconocedor()
    idioma = None if origen == "auto" else origen
    voces: list = []
    quien = 0
    ultimo = ""
    bloques: queue.Queue[np.ndarray] = queue.Queue(maxsize=400)
    with abrir_micro(bloques):
        calibracion = grabar(bloques, 0.5)
        ganancia = ganancia_de(calibracion)
        alto, bajo = umbrales(amplificar(calibracion, ganancia))
        if ganancia > 1:
            bajo = max(bajo, alto * 0.9)
        _, rms, db = niveles(calibracion)
        log.info("Fondo %.0f dBFS. Umbral de voz %.0f.", db, alto)
        if ganancia > 1:
            log.info("El micro entra bajo. Lo subo x%.0f.", ganancia)
        if rms < 5:
            print("El micrófono no recibe señal.")
        print("Habla cuando quieras.")
        frases = Frases(alto, bajo)
        avisado = False
        while True:
            try:
                crudo = bloques.get(timeout=0.5)
            except queue.Empty:
                continue
            pico_bloque, _, _ = niveles(crudo)
            if pico_bloque > 0 and pico_bloque * ganancia > 20000:
                nueva = 20000 / pico_bloque
                frases.alto *= nueva / ganancia
                frases.bajo *= nueva / ganancia
                ganancia = nueva
                if not avisado:
                    log.info("La voz se recortaría. Bajo la ganancia a x%.2f.", ganancia)
                    avisado = True
            bloque = amplificar(crudo, ganancia)
            audio = frases.meter(bloque)
            if audio is None:
                continue
            pico, _, _ = niveles(audio)
            texto, detectado, prob = transcribir(modelo, audio, idioma)
            if not idioma_fiable(idioma is not None, prob):
                log.info("Idioma inseguro: %s %.0f%%", detectado, prob * 100)
                print("No distingo el idioma. Elige el idioma al empezar.")
                continue
            origen_real = origen if idioma else detectado
            if not valido(texto):
                log.info("Sin transcripción fiable (pico %s)", pico)
                if pico >= 800:
                    print("No he entendido la frase.")
                continue
            if texto == ultimo:
                continue
            ultimo = texto
            voz = hablante(tono(audio), voces)
            if voz is not None:
                quien = voz
            color = COLORES[quien % len(COLORES)]
            print(f"{color}{texto}\033[0m", flush=True)
            try:
                salida = traducir(texto, origen_real, destino)
            except (requests.RequestException, ValueError, IndexError, KeyError) as error:
                log.warning("No se pudo traducir %r: %s", texto, error)
                print(f"No se pudo traducir: {error}")
                continue
            if salida != texto:
                print(f"{color}{salida}\033[0m", flush=True)
            decir(salida, destino)
            time.sleep(0.05)
            vaciar(bloques)
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
