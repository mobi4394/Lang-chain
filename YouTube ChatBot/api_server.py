import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from dotenv import load_dotenv

from rag_pipeline import (
    build_rag_chain,
    build_vector_store,
    build_video_document,
    extract_video_id,
    fetch_transcript,
    fetch_video_metadata,
)

load_dotenv()

if not os.getenv("GOOGLE_API_KEY") and os.getenv("GEMINI_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

VIDEO_CACHE: dict[str, dict] = {}
CACHE_LOCK = threading.Lock()


def get_or_load_video(url_or_id: str) -> dict:
    """Load and cache metadata + RAG chain for a YouTube video."""
    video_id = extract_video_id(url_or_id)
    with CACHE_LOCK:
        cached = VIDEO_CACHE.get(video_id)
    if cached is not None:
        return cached

    metadata = fetch_video_metadata(video_id)
    transcript = fetch_transcript(video_id, metadata=metadata)
    document_text = build_video_document(metadata, transcript)
    vector_store = build_vector_store(document_text)
    chain = build_rag_chain(vector_store)

    entry = {
        "video_id": video_id,
        "title": metadata.get("title", ""),
        "channel": metadata.get("channel", ""),
        "chain": chain,
    }
    with CACHE_LOCK:
        VIDEO_CACHE[video_id] = entry
    return entry


class ChatBotHandler(BaseHTTPRequestHandler):
    """HTTP handler for the YouTube ChatBot browser extension."""

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send_json(200, {"ok": True})

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        try:
            data = self._read_json()
        except Exception:
            self._send_json(400, {"error": "Invalid JSON body"})
            return

        if self.path == "/load":
            url = (data.get("url") or "").strip()
            if not url:
                self._send_json(400, {"error": "Missing 'url'"})
                return
            try:
                entry = get_or_load_video(url)
                self._send_json(
                    200,
                    {
                        "video_id": entry["video_id"],
                        "title": entry["title"],
                        "channel": entry["channel"],
                    },
                )
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if self.path == "/ask":
            video_id = (data.get("video_id") or "").strip()
            question = (data.get("question") or "").strip()
            if not video_id or not question:
                self._send_json(400, {"error": "Missing 'video_id' or 'question'"})
                return

            with CACHE_LOCK:
                entry = VIDEO_CACHE.get(video_id)
            if entry is None:
                try:
                    entry = get_or_load_video(video_id)
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                    return

            try:
                answer = entry["chain"].invoke(question)
                self._send_json(200, {"answer": answer})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        self._send_json(404, {"error": "Not found"})

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        print(f"[API] {self.address_string()} - {format % args}")


def main() -> None:
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError("GOOGLE_API_KEY is not set in .env")

    host = os.getenv("CHATBOT_HOST", "127.0.0.1")
    port = int(os.getenv("CHATBOT_PORT", "8000"))
    server = ThreadingHTTPServer((host, port), ChatBotHandler)
    print(f"YouTube ChatBot API listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
