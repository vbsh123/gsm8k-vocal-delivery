"""Azure speech synthesis for the exact text, style and voice in a prepared plan."""

import os
import time
from html import escape
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

STYLES = ("neutral", "angry", "happy", "sad")
AZURE_EXTRA_STYLES = (
    "excited",
    "terrified",
    "shouting",
    "whispering",
    "hopeful",
    "friendly",
    "unfriendly",
    "disgusted",
    "fearful",
)


class TransientTTSError(RuntimeError):
    pass


def azure_ssml(text, style, voice, intensity, rate_offset=0):
    content = escape(text)
    if rate_offset:
        content = f'<prosody rate="{rate_offset:+d}%">{content}</prosody>'
    mai = ":MAI-Voice-" in voice
    if style != "neutral":
        # MAI voices use "happy" directly, unlike Jenny's "cheerful".
        # Keep the documented MAI SSML form without a styledegree override.
        azure_style = style if mai else "cheerful" if style == "happy" else style
        degree = "" if mai else f' styledegree="{intensity}"'
        content = f'<mstts:express-as style="{azure_style}"{degree}>{content}</mstts:express-as>'
    namespace = "http://www.w3.org/2001/mstts" if mai else "https://www.w3.org/2001/mstts"
    return (
        '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
        f'xmlns:mstts="{namespace}" xml:lang="en-US">'
        f'<voice name="{escape(voice, quote=True)}">{content}</voice></speak>'
    )


def request_audio(url, body, headers):
    request = Request(url, data=body, headers=headers, method="POST")
    for attempt in range(3):
        delay = 2 ** (attempt + 1)
        try:
            with urlopen(request, timeout=180) as response:
                return response.read()
        except HTTPError as error:
            detail = error.read().decode(errors="replace")
            # Report Azure's explanation, never credentials echoed by a server.
            for name, value in headers.items():
                if value and name.lower() in ("ocp-apim-subscription-key", "xi-api-key", "authorization"):
                    detail = detail.replace(value, "[REDACTED]")
            detail = detail[:2000].strip() or "(empty response body)"
            retry_after = error.headers.get("Retry-After") if error.headers else None
            message = f"TTS HTTP {error.code}: {detail}"
            if retry_after:
                message += f"; Retry-After={retry_after}"
            if error.code not in (429, 500, 502, 503, 504):
                error.close()
                raise RuntimeError(message) from None
            error.close()
            print(message, flush=True)
            if attempt == 2:
                raise TransientTTSError(message) from None
            if retry_after:
                try:
                    seconds = float(retry_after)
                except ValueError:
                    seconds = 0
                if seconds > 60:
                    raise TransientTTSError(
                        message + "; retry later rather than repeatedly calling the service"
                    ) from None
                delay = max(delay, seconds)
        except (IncompleteRead, URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise TransientTTSError("TTS connection interrupted after three attempts") from None
        print(f"TTS download interrupted or service busy; retry {attempt + 1}/2 in {delay}s.", flush=True)
        time.sleep(delay)


def synthesize(ssml):
    region = os.environ["AZURE_SPEECH_REGION"]
    return request_audio(
        f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1",
        ssml.encode(),
        {
            "Ocp-Apim-Subscription-Key": os.environ["AZURE_SPEECH_KEY"],
            "Content-Type": "application/ssml+xml",
            "X-Microsoft-OutputFormat": "riff-24khz-16bit-mono-pcm",
            "User-Agent": "gsm8k-vocal-delivery",
        },
    )
