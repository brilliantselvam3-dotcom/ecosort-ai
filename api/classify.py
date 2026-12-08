from http.server import BaseHTTPRequestHandler
import json
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from server import build_system_prompt, classify_with_gemini, classify_with_huggingface


class handler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length))
        except Exception:
            self._send_json(400, {"error": {"message": "Invalid JSON request body."}})
            return

        image_b64 = body.get("image", "")
        media_type = body.get("media_type", "image/jpeg")
        zip_code = body.get("zip", "")

        if not image_b64:
            self._send_json(400, {"error": {"message": "No image data provided."}})
            return

        system_with_zip = build_system_prompt(zip_code)
        provider = os.environ.get("AI_PROVIDER", "").strip().lower()
        if provider == "gemini" or (not provider and os.environ.get("GEMINI_API_KEY", "").strip()):
            status, payload = classify_with_gemini(image_b64, media_type, system_with_zip)
        else:
            status, payload = classify_with_huggingface(image_b64, media_type, system_with_zip)
        self._send_json(status, payload)

    def _send_json(self, code, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)
