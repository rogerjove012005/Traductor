import logging
import os
import queue
import subprocess
import threading
import time
import wave
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"

import ctranslate2
import numpy as np
import sentencepiece as spm
import sounddevice as sd
from faster_whisper import WhisperModel
from huggingface_hub import snapshot_download

HZ = 16000
COLORES = ["\033[96m", "\033[93m", "\033[95m", "\033[92m", "\033[91m", "\033[94m"]
VOCES = {
    "ar": "Majed", "bg": "Daria", "bn": "Piya", "ca": "Montse", "cs": "Zuzana", "da": "Sara",
    "de": "Anna", "el": "Melina", "en": "Samantha", "es": "Mónica", "fi": "Satu", "fr": "Thomas",
    "he": "Carmit", "hi": "Lekha", "hr": "Lana", "hu": "Tünde", "id": "Damayanti", "it": "Alice",
    "ja": "Kyoko", "kk": "Aru", "kn": "Soumya", "ko": "Yuna", "lt": "Ona", "ms": "Amira",
    "nl": "Xander", "no": "Nora", "pl": "Zosia", "pt": "Luciana", "ro": "Ioana", "ru": "Milena",
    "sk": "Laura", "sl": "Tina", "sv": "Alva", "ta": "Vani", "te": "Geeta", "th": "Kanya",
    "tr": "Yelda", "uk": "Lesya", "vi": "Linh", "zh": "Tingting",
}
NOMBRES = {
    "ca": "ca", "cat": "ca", "catalan": "ca", "català": "ca",
    "es": "es", "español": "es", "espanol": "es",
    "en": "en", "ingles": "en", "inglés": "en",
    "fr": "fr", "frances": "fr", "francés": "fr",
    "it": "it", "italiano": "it",
    "pt": "pt", "por": "pt", "portugues": "pt", "portugués": "pt", "português": "pt",
    "ru": "ru", "rus": "ru", "ruso": "ru", "rusa": "ru",
    "de": "de", "aleman": "de", "alemán": "de",
    "nl": "nl", "holandes": "nl", "holandés": "nl", "neerlandes": "nl", "neerlandés": "nl",
    "pl": "pl", "polaco": "pl",
    "ja": "ja", "japones": "ja", "japonés": "ja",
    "sv": "sv", "sueco": "sv",
    "da": "da", "danes": "da", "danés": "da",
    "fi": "fi", "fines": "fi", "finlandes": "fi", "finlandés": "fi",
    "no": "no", "noruego": "no",
    "cs": "cs", "checo": "cs",
    "sk": "sk", "eslovaco": "sk",
    "hr": "hr", "croata": "hr",
    "ro": "ro", "rumano": "ro",
    "hu": "hu", "hungaro": "hu", "húngaro": "hu",
    "el": "el", "griego": "el",
    "tr": "tr", "turco": "tr",
    "uk": "uk", "ucraniano": "uk",
    "bg": "bg", "bulgaro": "bg", "búlgaro": "bg",
    "he": "he", "hebreo": "he",
    "ar": "ar", "arabe": "ar", "árabe": "ar",
    "hi": "hi", "hindi": "hi",
    "id": "id", "indonesio": "id",
    "ms": "ms", "malayo": "ms",
    "th": "th", "tailandes": "th", "tailandés": "th",
    "vi": "vi", "vietnamita": "vi",
    "ko": "ko", "coreano": "ko",
    "zh": "zh", "chino": "zh",
    "kn": "kn", "canara": "kn", "canares": "kn", "canarés": "kn",
    "te": "te", "telugu": "te",
    "ta": "ta", "tamil": "ta",
    "bn": "bn", "bengali": "bn", "bengalí": "bn",
    "sl": "sl", "esloveno": "sl",
    "lt": "lt", "lituano": "lt",
    "kk": "kk", "kazajo": "kk",
}
PISTAS = {
    "es": "Conversación en español.", "ca": "Conversa en català.", "en": "Conversation in English.",
    "it": "Conversazione in italiano.", "fr": "Conversation en français.", "pt": "Conversa em português.",
    "ru": "Разговор на русском.", "de": "Unterhaltung auf Deutsch.", "nl": "Gesprek in het Nederlands.",
    "pl": "Rozmowa po polsku.", "ja": "日本語の会話。", "sv": "Samtal på svenska.", "da": "Samtale på dansk.",
    "fi": "Keskustelu suomeksi.", "no": "Samtale på norsk.", "cs": "Rozhovor v češtině.",
    "sk": "Rozhovor po slovensky.", "hr": "Razgovor na hrvatskom.", "ro": "Conversație în română.",
    "hu": "Beszélgetés magyarul.", "el": "Συζήτηση στα ελληνικά.", "tr": "Türkçe konuşma.",
    "uk": "Розмова українською.", "bg": "Разговор на български.", "he": "שיחה בעברית.",
    "ar": "محادثة بالعربية.", "hi": "हिंदी में बातचीत।", "id": "Percakapan dalam bahasa Indonesia.",
    "ms": "Perbualan dalam bahasa Melayu.", "th": "บทสนทนาภาษาไทย", "vi": "Cuộc trò chuyện bằng tiếng Việt.",
    "ko": "한국어 대화.", "zh": "用中文对话。", "kn": "ಕನ್ನಡದಲ್ಲಿ ಸಂಭಾಷಣೆ.", "te": "తెలుగులో సంభాషణ.",
    "ta": "தமிழில் உரையாடல்.", "bn": "বাংলায় কথোপকথন।", "sl": "Pogovor v slovenščini.",
    "lt": "Pokalbis lietuviškai.", "kk": "Қазақша сөйлесу.",
}
TRADUCTOR = None
PIEZAS = None
NLLB = {
    "ar": "arb_Arab", "bg": "bul_Cyrl", "bn": "ben_Beng", "ca": "cat_Latn", "cs": "ces_Latn",
    "da": "dan_Latn", "de": "deu_Latn", "el": "ell_Grek", "en": "eng_Latn", "es": "spa_Latn",
    "fi": "fin_Latn", "fr": "fra_Latn", "he": "heb_Hebr", "hi": "hin_Deva", "hr": "hrv_Latn",
    "hu": "hun_Latn", "id": "ind_Latn", "it": "ita_Latn", "ja": "jpn_Jpan", "kk": "kaz_Cyrl",
    "kn": "kan_Knda", "ko": "kor_Hang", "lt": "lit_Latn", "ms": "zsm_Latn", "nl": "nld_Latn",
    "no": "nob_Latn", "pl": "pol_Latn", "pt": "por_Latn", "ro": "ron_Latn", "ru": "rus_Cyrl",
    "sk": "slk_Latn", "sl": "slv_Latn", "sv": "swe_Latn", "ta": "tam_Taml", "te": "tel_Telu",
    "th": "tha_Thai", "tr": "tur_Latn", "uk": "ukr_Cyrl", "vi": "vie_Latn", "zh": "zho_Hans",
}
ORDENES = {
    "repite": "repite", "otra": "repite", "otra vez": "repite",
    "cambia": "cambia", "swap": "cambia", "voltea": "cambia",
    "pausa": "pausa", "calla": "pausa",
    "sigue": "sigue", "continua": "sigue", "continúa": "sigue",
    "copia": "copia",
    "deprisa": "deprisa", "mas rapido": "deprisa", "más rápido": "deprisa",
    "despacio": "despacio", "mas lento": "despacio", "más lento": "despacio",
    "mudo": "mudo", "silencio": "mudo", "voz": "voz", "habla": "voz",
    "original": "original", "oido": "original", "oído": "original",
    "guarda": "guarda", "ayuda": "ayuda", "help": "ayuda",
}
AYUDA = "Órdenes: repite, original, cambia, pausa, sigue, mudo, voz, copia, deprisa, despacio. hablo ca / a es cambia el idioma."
log = logging.getLogger("traductor")
ALTURA_VOZ = 220.0
SUELO_VOZ = 150.0

def pedir(pregunta: str) -> str:
    texto = input(pregunta).strip().lower()
    if texto in ("auto", "automatico", "automático", "detectar"):
        return "auto"
    if texto in ("en-us", "en_us"):
        return "en"
    return NOMBRES.get(texto, texto)
def cargar_traductor() -> None:
    global TRADUCTOR, PIEZAS
    if TRADUCTOR is not None:
        return
    ruta = Path(snapshot_download("Adom4600/nllb-200-distilled-600M-ct2-int8"))
    PIEZAS = spm.SentencePieceProcessor(model_file=str(ruta / "sentencepiece.bpe.model"))
    TRADUCTOR = ctranslate2.Translator(str(ruta), device="cpu", compute_type="int8")
def traducir(texto: str, origen: str, destino: str) -> str:
    if origen == destino or not texto:
        return texto
    cargar_traductor()
    fuente, meta = NLLB[origen], NLLB[destino]
    tokens = [fuente] + PIEZAS.encode(texto, out_type=str) + ["</s>"]
    resultado = TRADUCTOR.translate_batch([tokens], target_prefix=[[meta]], beam_size=4)
    limpios = [t for t in resultado[0].hypotheses[0] if t not in (meta, "</s>", "<s>")]
    return PIEZAS.decode(limpios).strip()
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
        aviso = {"lleno": False}

        def al_llegar(indata, frames, tiempo, estado) -> None:
            if estado:
                log.warning("Audio: %s", estado)
            bloque = np.asarray(indata)
            bloque = bloque.mean(axis=1) if bloque.ndim == 2 and bloque.shape[1] > 1 else bloque.reshape(-1)
            bloque = np.ascontiguousarray(a_16k(bloque, velocidad), dtype="int16")
            try:
                salida.put_nowait(bloque)
                aviso["lleno"] = False
            except queue.Full:
                if not aviso["lleno"]:
                    log.warning("El proceso va más lento que el micrófono; conservo el principio de la frase")
                    aviso["lleno"] = True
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
    centro = (inicio + ancho // 2) * 320
    medidas = []
    for pos in range(max(0, centro - 4800), min(len(senal) - 1024, centro + 4800), 320):
        hercio = _f0(senal[pos : pos + 1024])
        if hercio:
            medidas.append(hercio)
    if len(medidas) < 3:
        return None
    orden = np.sort(np.asarray(medidas, dtype="float64"))
    medio = float(orden[len(orden) // 2])
    cents = np.abs(1200 * np.log2(orden / medio))
    if float(np.median(cents)) > 80:
        return None
    return medio
def _f0(trozo: np.ndarray):
    x = trozo - trozo.mean()
    if float(np.max(np.abs(x))) < 200:
        return None
    ancho = len(x)
    desde, hasta = HZ // 400, min(HZ // 70, ancho // 2 - 1)
    if hasta <= desde:
        return None
    dif = np.empty(hasta + 2, dtype="float64")
    dif[0] = 0.0
    for tau in range(1, hasta + 2):
        resta = x[: ancho - tau] - x[tau:]
        dif[tau] = float(np.dot(resta, resta))
    suma = np.cumsum(dif)
    norma = np.ones_like(dif)
    norma[1:] = dif[1:] * np.arange(1, len(dif)) / np.maximum(suma[1:], 1e-9)
    periodo = None
    for tau in range(desde, hasta):
        if norma[tau] < 0.15 and norma[tau] <= norma[tau + 1]:
            periodo = tau
            break
    if periodo is None:
        periodo = desde + int(np.argmin(norma[desde:hasta]))
        if norma[periodo] > 0.30:
            return None
    izq, centro, der = norma[periodo - 1], norma[periodo], norma[periodo + 1]
    curva = izq - 2 * centro + der
    if curva != 0:
        periodo += float(np.clip(0.5 * (izq - der) / curva, -0.5, 0.5))
    if periodo <= 0:
        return None
    return float(HZ / periodo)
def hablante(frecuencia, voces: list) -> int | None:
    if not frecuencia:
        return None
    mejor, distancia = None, 4.5
    for i, voz in enumerate(voces):
        semitonos = abs(12 * np.log2(frecuencia / voz))
        if semitonos < distancia:
            mejor, distancia = i, semitonos
    if mejor is None:
        voces.append(float(frecuencia))
        return len(voces) - 1
    voces[mejor] = voces[mejor] * 0.9 + float(frecuencia) * 0.1
    return mejor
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
        if self.bajos < 25 and len(self.actual) < 50 * 5:
            return None
        audio = np.concatenate(self.actual)
        self.actual, self.pre, self.hablando, self.altos, self.bajos = [], [], False, 0, 0
        return audio
def cargar_reconocedor(_idioma: str | None = None) -> WhisperModel:
    try:
        return WhisperModel("medium", device="mps", compute_type="float16")
    except Exception as error:
        log.warning("MPS no disponible (%s). Uso la CPU.", error)
        return WhisperModel("medium", device="cpu", compute_type="int8")
def fragmento_util(silencio: float, logprob: float, pico: int) -> bool:
    if logprob < -1.0:
        return False
    return not (silencio > 0.6 and pico < 1500)
def transcribir(modelo: WhisperModel, muestras: np.ndarray, idioma: str | None, pista: str = "") -> tuple[str, str, float]:
    if len(muestras) < HZ // 5 or int(np.max(np.abs(muestras))) < 80:
        log.info("Audio vacío o en silencio")
        return "", "", 0.0
    texto, detectado, prob, flojo = oir(modelo, muestras, idioma, 1, pista)
    if flojo:
        log.info("Poca confianza. Vuelvo a leer la misma frase.")
        texto, detectado, prob, _ = oir(modelo, muestras, idioma, 5, pista)
    return texto, detectado, prob
def oir(modelo: WhisperModel, muestras: np.ndarray, idioma: str | None, beam: int, pista: str = "") -> tuple[str, str, float, bool]:
    pico = int(np.max(np.abs(muestras))) if len(muestras) else 0
    kwargs = {"language": idioma, "vad_filter": True, "vad_parameters": {"threshold": 0.35, "min_silence_duration_ms": 300, "speech_pad_ms": 400}, "beam_size": beam, "condition_on_previous_text": False}
    aviso = PISTAS.get(idioma or "", "")
    if pista:
        aviso = f"{aviso} {pista}".strip()
    if aviso:
        kwargs["initial_prompt"] = aviso[-180:]
    segmentos, info = modelo.transcribe(muestras.astype("float32") / 32768, **kwargs)
    partes = []
    for segmento in segmentos:
        if not fragmento_util(segmento.no_speech_prob, segmento.avg_logprob, pico):
            log.info("Descarto un fragmento poco fiable (silencio %.2f, log %.2f)", segmento.no_speech_prob, segmento.avg_logprob)
            continue
        if segmento.text.strip():
            partes.append(segmento.text.strip())
    texto = " ".join(partes).strip()
    return texto, info.language or "", float(info.language_probability or 0), not valido(texto)
def valido(texto: str) -> bool:
    return sum(c.isalpha() for c in texto) >= 2
def idioma_fiable(forzado: bool, probabilidad: float) -> bool:
    return forzado or probabilidad >= 0.6
def clasificar(linea: str) -> tuple[str, str]:
    texto = linea.strip().lower()
    if texto in ORDENES:
        return ORDENES[texto], ""
    partes = texto.split()
    if len(partes) == 2 and partes[0] in ("hablo", "oigo"):
        codigo = NOMBRES.get(partes[1], partes[1])
        if codigo in VOCES:
            return "hablo", codigo
    if len(partes) == 2 and partes[0] == "a":
        codigo = NOMBRES.get(partes[1], partes[1])
        if codigo in VOCES:
            return "destino", codigo
    return "", ""
def copiar(texto: str) -> None:
    try:
        subprocess.run(["pbcopy"], input=texto.encode(), check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        log.warning("No se ha podido copiar: %s", error)
def apuntar(original: str, traduccion: str) -> None:
    ruta = Path(__file__).with_name("conversacion.txt")
    vacio = not ruta.exists() or ruta.stat().st_size == 0
    with ruta.open("a", encoding="utf-8") as archivo:
        if vacio:
            archivo.write(time.strftime("%Y-%m-%d %H:%M") + "\n\n")
        archivo.write(f"{original}\n{traduccion}\n\n")
def decir(texto: str, idioma: str, ritmo: int | None = None) -> None:
    comando = ["say"]
    if ritmo:
        comando += ["-r", str(ritmo)]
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
    codigos = ", ".join(sorted(VOCES))
    origen = pedir(f"Hablas ({codigos}, auto...): ")
    destino = pedir(f"Traducir a ({codigos}...): ")
    print("Cargando... Ctrl+C para parar.")
    modelo = cargar_reconocedor(None if origen == "auto" else origen)
    log.info("Oído: medium.")
    cargar_traductor()
    idioma = None if origen == "auto" else origen
    voces: list = []
    quien = 0
    ultimo = ""
    pausa = False
    mudo = False
    ritmo = None
    ultima = ""
    mandos: queue.Queue[tuple[str, str]] = queue.Queue()

    def leer_ordenes() -> None:
        while True:
            try:
                linea = input()
            except (EOFError, KeyboardInterrupt):
                return
            clave, extra = clasificar(linea)
            if clave:
                mandos.put((clave, extra))
            elif linea.strip():
                print("No conozco esa orden. Escribe ayuda.")

    threading.Thread(target=leer_ordenes, daemon=True).start()
    bloques: queue.Queue[np.ndarray] = queue.Queue(maxsize=1500)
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
        print(AYUDA)
        print("Guardo lo dicho en conversacion.txt.")
        frases = Frases(alto, bajo)
        avisado = False
        while True:
            while True:
                try:
                    clave, extra = mandos.get_nowait()
                except queue.Empty:
                    break
                if clave == "repite":
                    if ultima:
                        decir(ultima, destino, ritmo)
                    else:
                        print("Todavía no hay una frase.")
                elif clave == "original":
                    if ultimo:
                        decir(ultimo, origen if origen != "auto" else "es", ritmo)
                    else:
                        print("Todavía no hay una frase.")
                elif clave == "cambia":
                    if origen == "auto":
                        print("Para cambiar el sentido, elige el idioma al empezar.")
                    else:
                        origen, destino = destino, origen
                        idioma = origen
                        vaciar(bloques)
                        print(f"Ahora hablas {origen} y traduzco a {destino}.")
                elif clave == "hablo":
                    origen, idioma = extra, extra
                    vaciar(bloques)
                    print(f"Ahora te oigo en {origen}.")
                elif clave == "destino":
                    destino = extra
                    print(f"Ahora traduzco a {destino}.")
                elif clave == "pausa":
                    pausa = True
                    print("En pausa. Escribe sigue para volver a oír.")
                elif clave == "sigue":
                    pausa = False
                    vaciar(bloques)
                    print("Vuelvo a escuchar.")
                elif clave == "mudo":
                    mudo = True
                    print("Solo escribo. Escribe voz para oírlo.")
                elif clave == "voz":
                    mudo = False
                    print("Vuelvo a hablar.")
                elif clave == "copia":
                    if ultima:
                        copiar(ultima)
                        print("Copiado.")
                    else:
                        print("Todavía no hay una frase.")
                elif clave == "deprisa":
                    ritmo = min(240, (ritmo or 175) + 25)
                    print(f"Hablo más rápido ({ritmo}).")
                elif clave == "despacio":
                    ritmo = max(120, (ritmo or 175) - 25)
                    print(f"Hablo más despacio ({ritmo}).")
                elif clave == "guarda":
                    print("La conversación está en conversacion.txt.")
                elif clave == "ayuda":
                    print(AYUDA)
            try:
                crudo = bloques.get(timeout=0.5)
            except queue.Empty:
                continue
            if pausa:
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
            texto, detectado, prob = transcribir(modelo, audio, idioma, ultimo)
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
            except (OSError, RuntimeError, ValueError, IndexError, KeyError) as error:
                log.warning("No se pudo traducir %r: %s", texto, error)
                print(f"No se pudo traducir: {error}")
                continue
            if salida != texto:
                print(f"{color}{salida}\033[0m", flush=True)
            ultima = salida
            apuntar(texto, salida)
            if not mudo:
                decir(salida, destino, ritmo)
            time.sleep(0.05)
            vaciar(bloques)
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
