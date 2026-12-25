#!/usr/bin/env python3
"""
Ishaara web server.

    uv run python app.py            # opens http://localhost:8000
    uv run python app.py --no-open

Serves the single-page app and these engines:
  * Sign -> Text, words: the browser tracks hands and body with MediaPipe and
    posts one landmark clip per sign to POST /api/sign (src/signs/, 200 signs).
  * Sign -> Text, handshapes: camera frames go to POST /api/detect, where the
    DETR detector (src/detector.py) runs on the GPU (MPS/CUDA) or CPU.
  * Text -> Sign: POST /api/translate turns English into an ASL gloss plan
    (src/text2sign), which the browser animates on the 3D avatar.
  * Speech -> Sign: POST /api/transcribe runs local Whisper (src/speech.py) on
    microphone audio; the text then goes through Text -> Sign.
  * Watch: the speech of a video file (/api/watch/open, /units, /close) or of
    another tab or the microphone (/api/watch/live) becomes signs with their
    times (src/interpreter.py), for the avatar next to the picture.

Only this computer can connect, and only the page and its web files are served.

The command-line OpenCV demo is still available: uv run python src/realtime.py
"""

import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import webbrowser
from functools import lru_cache
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HOST = "127.0.0.1"   # this computer only; "" would accept the whole network
PORT = 8000
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# The only files the browser may read. The rest of the project (.git, training
# photos, source code) stays private. wlasl_eval is for tools/video_eval.html.
INDEX = os.path.join(BASE_DIR, "index.html")
PUBLIC_DIRS = (os.path.join(BASE_DIR, "static", ""), os.path.join(BASE_DIR, "data", "wlasl_eval", ""))
MAX_FRAME_BYTES = 2_000_000

sys.path.insert(0, os.path.join(BASE_DIR, "src"))
import text2sign  # noqa: E402  (pure Python)
from detector import detector  # noqa: E402  (imports PyTorch lazily)
from interpreter import interpreter  # noqa: E402  (running speech -> timed signs)
from speech import SAMPLE_RATE, recognizer  # noqa: E402  (imports Whisper lazily)
from signs.recognizer import recognizer as words  # noqa: E402  (200-sign word model)

MAX_AUDIO_BYTES = 2 * SAMPLE_RATE * 60   # one minute of 16-bit PCM
FREE_DISK = 1_000_000_000                # bytes to leave free when a video is copied for reading


@lru_cache(maxsize=1)
def sign_data_json(stamp):
    """The body of /api/sign-data. It is several MB, so it is only built again when a sign file changes."""
    return json.dumps(text2sign.sign_data(), separators=(",", ":")).encode("utf-8")


class IshaaraHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=BASE_DIR, **kwargs)

    def log_message(self, fmt, *args):
        # the camera posts many frames per second; only log page/static requests
        if not self.path.startswith("/api/"):
            super().log_message(fmt, *args)

    def _send_json(self, data, status_code=200):
        body = data if isinstance(data, bytes) else json.dumps(data).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _from_our_page(self):
        """Other websites open in the browser may not use the Watch routes: they read
        and write files. A browser names the page a request comes from in Origin."""
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        return host.rsplit(":", 1)[0] in {"localhost", "127.0.0.1"} and origin in {None, f"http://{host}"}

    def _receive_video(self):
        """Copy the request body to a temporary file, which the interpreter deletes after reading its sound."""
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0:
            raise ValueError("the file is empty")
        if shutil.disk_usage(tempfile.gettempdir()).free < length + FREE_DISK:
            raise ValueError("there is not enough free space on this computer to read this video")
        with tempfile.NamedTemporaryFile(prefix="ishaara-", suffix=".video", delete=False) as f:
            try:
                while length:
                    piece = self.rfile.read(min(length, 1 << 20))
                    if not piece:
                        raise ValueError("the file did not arrive completely")
                    f.write(piece)
                    length -= len(piece)
            except BaseException:
                os.unlink(f.name)
                raise
        return f.name

    def _stream_units(self, query):
        """One JSON object per line, sent as soon as a stretch of speech is understood."""
        media = interpreter.find(query.get("id", [""])[0])
        start, until = float(query.get("from", ["0"])[0]), float(query.get("until", ["inf"])[0])
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            for item in media.units(start, until):
                self.wfile.write(json.dumps(item).encode("utf-8") + b"\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass                              # the viewer jumped elsewhere or closed the page
        except Exception as e:                # the headers are out: report it in the stream
            self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8") + b"\n")

    def _read_body(self, limit):
        length = int(self.headers.get("Content-Length", 0))
        if not 0 < length <= limit:
            raise ValueError(f"request body must be 1..{limit} bytes")
        return self.rfile.read(length)

    def send_head(self):
        """Every file request (GET and HEAD) comes through here: allow INDEX and PUBLIC_DIRS only."""
        if urlparse(self.path).path in ("", "/"):
            self.path = "/index.html"
        path = self.translate_path(self.path)   # already resolves ".." and %-escapes
        if path != INDEX and not path.startswith(PUBLIC_DIRS):
            self.send_error(404, "File not found")
            return None
        return super().send_head()

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/health":
            return self._send_json({"ok": True, "detector": detector.info(), "speech": recognizer.info(), "words": words.info()})
        if path == "/api/sign-data":
            return self._send_json(sign_data_json(text2sign.data_stamp()))
        if path == "/api/detector":
            # ?load=1 loads the model now so the first camera frame is fast
            if parse_qs(parsed.query).get("load") == ["1"]:
                try:
                    detector.load()
                except Exception:
                    pass   # reported through info()["error"]
            return self._send_json(detector.info())
        if path == "/api/signs":
            try:
                return self._send_json({"signs": words.vocabulary()})
            except Exception as e:
                return self._send_json({"error": str(e)}, status_code=503)
        if path == "/api/watch/units" and self._from_our_page():
            try:
                return self._stream_units(parse_qs(parsed.query))
            except KeyError as e:
                return self._send_json({"error": e.args[0]}, status_code=404)
            except ValueError as e:
                return self._send_json({"error": str(e)}, status_code=400)
        if path.startswith("/api/"):
            return self._send_json({"error": "Not Found"}, status_code=404)
        return super().do_GET()

    def _watch(self, action, query):
        if not self._from_our_page():
            return self._send_json({"error": "Not allowed from another page"}, status_code=403)
        try:
            if action == "open":
                media = interpreter.open(self._receive_video(), delete=True)
                return self._send_json({"id": media.id, "duration": media.duration})
            if action == "wake":              # the viewer is about to share a tab or the microphone
                recognizer.wake()
                return self._send_json({"ok": True})
            if action == "live":
                final = query.get("final") == ["1"]
                sound = b"" if final and self.headers.get("Content-Length") == "0" else self._read_body(MAX_AUDIO_BYTES)
                return self._send_json(interpreter.feed(query["session"][0], sound, final))
            if action == "close":
                interpreter.close(query["id"][0])
                return self._send_json({"ok": True})
        except KeyError as e:
            return self._send_json({"error": f"missing {e}"}, status_code=400)
        except ValueError as e:
            return self._send_json({"error": str(e)}, status_code=400)
        except Exception as e:
            return self._send_json({"error": str(e)}, status_code=503)
        return self._send_json({"error": "Not Found"}, status_code=404)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path.startswith("/api/watch/"):
            return self._watch(path.rsplit("/", 1)[1], parse_qs(parsed.query))

        if path == "/api/detect":
            try:
                frame = self._read_body(MAX_FRAME_BYTES)
            except ValueError as e:
                return self._send_json({"error": str(e)}, status_code=400)
            try:
                return self._send_json(detector.detect(frame))
            except Exception as e:
                return self._send_json({"error": str(e)}, status_code=503 if detector.error else 400)

        if path == "/api/sign":
            try:
                body = json.loads(self._read_body(5_000_000))
                return self._send_json(words.recognize(body["frames"]))
            except (ValueError, KeyError, TypeError) as e:
                return self._send_json({"error": str(e)}, status_code=400)
            except Exception as e:
                return self._send_json({"error": str(e)}, status_code=503)

        if path == "/api/transcribe":
            try:
                audio = self._read_body(MAX_AUDIO_BYTES)
            except ValueError as e:
                return self._send_json({"error": str(e)}, status_code=400)
            try:
                return self._send_json(recognizer.transcribe(audio))
            except ValueError as e:
                return self._send_json({"error": str(e)}, status_code=400)
            except Exception as e:
                return self._send_json({"error": str(e)}, status_code=503)

        if path == "/api/translate":
            try:
                body = json.loads(self._read_body(100_000))
                return self._send_json(text2sign.translate(str(body.get("text", ""))[:2000]))
            except Exception as e:
                return self._send_json({"error": str(e)}, status_code=400)

        return self._send_json({"error": "Not Found"}, status_code=404)


def preload_models():
    """Load the models in the background so the first frame and first sentence are fast."""
    try:
        detector.load()
        info = detector.info()
        print(f"[ishaara] sign detector ready: {info['weights']} on {info['device']}")
    except Exception as e:
        print(f"[ishaara] sign detector unavailable: {e}")
    try:
        words.load()
        print(f"[ishaara] word recogniser ready: {words.info()['signs']} signs")
    except Exception as e:
        print(f"[ishaara] word recogniser unavailable: {e}")
    try:
        recognizer.wake()
        print(f"[ishaara] speech recogniser ready: whisper {recognizer.info()['model']}")
    except Exception as e:
        print(f"[ishaara] speech recogniser unavailable: {e}")


def port_in_use(port):
    """True if a program already answers at localhost:port. Binding cannot tell us:
    macOS lets this server share a port with a program that listens on every address."""
    try:
        socket.create_connection(("localhost", port), timeout=0.5).close()
        return True
    except OSError:
        return False


class IshaaraServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128     # a page asks for many files at once; with the usual 5 some of them are refused


def make_server(port=PORT):
    """Listen on HOST, on the first free port from `port` up."""
    while port_in_use(port):
        port += 1
    return IshaaraServer((HOST, port), IshaaraHandler)


def run_server(port=PORT, auto_open=True):
    httpd = make_server(port)
    url = f"http://localhost:{httpd.server_port}"
    print("=" * 60)
    print(f"🤟 Ishaara running at {url}   (Ctrl+C to stop)")
    print("=" * 60)
    threading.Thread(target=preload_models, daemon=True).start()
    if auto_open:
        threading.Timer(0.8, webbrowser.open, args=(url,)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        print("\n[ishaara] server stopped.")


if __name__ == "__main__":
    import models
    if missing := models.ensure():
        print(f"Running without {', '.join(missing)}. Fetch later with: uv run python src/models.py")
    run_server(PORT, auto_open="--no-open" not in sys.argv)
