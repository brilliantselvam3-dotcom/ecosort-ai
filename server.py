#!/usr/bin/env python3
"""
Local dev server for EcoSort AI.
- Serves static files from the current directory
- Proxies POST /classify -> Local Ollama Vision AI (default, free, no API key)
  or Hugging Face Inference Providers (when AI_PROVIDER=huggingface)

Usage:
  1. Ensure Ollama is running with a vision model: ollama pull qwen2.5vl:3b
  2. Start the server:       python3 server.py
  3. Open in browser:        http://localhost:8080
"""

import http.server
import json
import os
import re
import ssl
import urllib.error
import urllib.request

# Auto-load .env file if present
_env_path = os.path.join(os.path.dirname(__file__), ".env")
if os.path.exists(_env_path):
    with open(_env_path) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip())

PORT = 8080
DEFAULT_PROVIDER = "ollama"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_OLLAMA_MODEL = "qwen2.5vl:3b"
DEFAULT_HF_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
HF_API_URL = "https://router.huggingface.co/v1/chat/completions"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

SYSTEM_PROMPT = """You are EcoSort AI, a waste-sorting and sustainability vision assistant.
Analyze the uploaded product image and return ONLY a raw JSON object (no markdown fences, no extra text) with these exact keys:
{
  "product_name": "short name of the item (or 'Unclear image' if not identifiable)",
  "bin": "recycle" | "compost" | "donate" | "ewaste" | "hazardous" | "landfill",
  "detected_material": "plastic" | "paper" | "glass" | "metal" | "cardboard" | "organic" | "textile" | "e-waste" | "mixed" | "other",
  "waste_category": "wet waste" | "dry waste" | "recyclable" | "non-recyclable",
  "recyclable_status": "Recyclable" | "Non-recyclable" | "Conditionally recyclable" | "Unclear",
  "recycling_method": "possible recycling methods or 'Not applicable' if non-recyclable",
  "disposal_recommendation": "clear, practical disposal and prep instructions telling the user which of the 6 bins to use and any prep step (e.g. rinse, flatten, fold/bag)",
  "environmental_impact": "concise environmental impact note (e.g. decomposition time, pollution or recycling benefit)",
  "estimated_weight": "practical visual weight estimate marked as an estimate, e.g. '~30g (est.)', '~450g (est.)', '~1.5 kg (est.)'",
  "confidence": "high" | "medium" | "low",
  "explanation": "brief reasoning for the chosen bin and weight estimate, or a polite request to upload a clearer image if unclear"
}

6-Bin Guide (always pick the single best bin):
- "recycle": clean plastic bottles/containers, metal cans, glass bottles/jars, clean paper and cardboard.
- "compost": food scraps, fruit/veg peels, coffee grounds, yard waste, certified compostable paper/cups.
- "donate": usable clothing, folded textiles/towels, shoes, bags, furniture, books, or household goods in good condition.
- "ewaste": electronics, phones, laptops, chargers, cables, small appliances.
- "hazardous": batteries, paint, chemicals, aerosol cans, fluorescent bulbs, medical sharps.
- "landfill": soiled/greasy packaging, multi-layer wrappers, Styrofoam, broken ceramics, or items that cannot be recycled, composted, or donated.

Weight Estimation Rules:
- Always provide a realistic visual weight estimate based on the item type and apparent size/quantity (e.g. single 500ml plastic bottle ~20g, folded cotton towel ~300g, stack of 8 folded shirts/towels ~2.4 kg). Label it as an estimate like '~300g (est.)' or '~2.4 kg (est.)'.
- Only set "estimated_weight" to "Unable to estimate" if the image is too unclear to identify the item.
- If the image is blurry, dark, obstructed, or not an identifiable item, set "product_name" to "Unclear image", "confidence" to "low", "recyclable_status" to "Unclear", and ask the user in "explanation" and "disposal_recommendation" to upload another clearer image instead of guessing.
- Location guidance: Give general, widely-applicable US guidance."""


def _extract_json(text):
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned)


def build_system_prompt(zip_code=""):
    zip_code = (zip_code or "").strip()
    zip_context = (
        f"The user's ZIP code is {zip_code}. Tailor disposal guidance to typical programs in that area "
        "if known, or state plainly that general US guidance is provided."
        if zip_code
        else "No location was given, so give general, widely-applicable US guidance."
    )
    return SYSTEM_PROMPT.replace(
        "Give general, widely-applicable US guidance.", zip_context
    )


def classify_with_huggingface(image_b64, media_type, system_with_zip):
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        return 500, {"error": {"message": "HF_TOKEN is not set. Add HF_TOKEN to .env or Vercel Environment Variables."}}

    hf_model = os.environ.get("HF_MODEL", DEFAULT_HF_MODEL).strip() or DEFAULT_HF_MODEL
    hf_payload = {
        "model": hf_model,
        "messages": [
            {"role": "system", "content": system_with_zip},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{media_type};base64,{image_b64}"},
                    },
                    {
                        "type": "text",
                        "text": "Analyze this product image for waste sorting and return ONLY the JSON object.",
                    },
                ],
            },
        ],
        "max_tokens": 900,
        "temperature": 0.2,
    }

    req = urllib.request.Request(
        HF_API_URL,
        data=json.dumps(hf_payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {hf_token}",
        },
        method="POST",
    )

    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    try:
        with urllib.request.urlopen(req, context=ctx, timeout=60) as resp:
            hf_data = json.loads(resp.read().decode("utf-8"))

        choices = hf_data.get("choices") or []
        if not choices:
            return 502, {"error": {"message": "Hugging Face returned an empty response."}}

        content = choices[0].get("message", {}).get("content", "").strip()
        print(f"  [DEBUG] HF raw response ({hf_model}): {content[:300]}")
        parsed = _extract_json(content)
        return 200, parsed

    except urllib.error.HTTPError as e:
        raw_err = e.read().decode("utf-8", errors="replace")
        detail = raw_err
        try:
            err_json = json.loads(raw_err)
            detail = err_json.get("error", {}).get("message") or err_json.get("message") or raw_err
        except Exception:
            pass

        if e.code in (401, 403):
            return e.code, {"error": {"message": "Invalid or unauthorized Hugging Face token (HF_TOKEN)."}}
        if e.code == 402:
            return 402, {"error": {"message": "Hugging Face Inference Providers credits exhausted. Purchase pre-paid credits or subscribe to Hugging Face PRO."}}
        if e.code in (404, 422):
            return e.code, {"error": {"message": f"Model '{hf_model}' is unavailable: {detail}"}}
        if e.code == 429:
            return 429, {"error": {"message": "Hugging Face rate limit exceeded. Please wait a moment and try again."}}
        return e.code, {"error": {"message": f"Hugging Face API error ({e.code}): {detail}"}}

    except urllib.error.URLError as e:
        return 502, {"error": {"message": f"Could not reach Hugging Face API: {e.reason}"}}
    except json.JSONDecodeError:
        return 502, {"error": {"message": "Model returned invalid JSON. Please try scanning the image again."}}
    except Exception as e:
        return 500, {"error": {"message": f"Unexpected server error: {str(e)}"}}


def classify_with_gemini(image_b64, media_type, system_with_zip):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return 500, {"error": {"message": "GEMINI_API_KEY is not set. Add GEMINI_API_KEY to .env or Vercel Environment Variables."}}

    model = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    url = f"{GEMINI_API_BASE}/{model}:generateContent?key={api_key}"
    payload = {
        "system_instruction": {"parts": [{"text": system_with_zip}]},
        "contents": [
            {
                "parts": [
                    {"inline_data": {"mime_type": media_type, "data": image_b64}},
                    {"text": "Analyze this product image for waste sorting and return ONLY the JSON object."},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 900,
            "responseMimeType": "application/json",
        },
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        candidates = data.get("candidates") or []
        if not candidates:
            return 502, {"error": {"message": "Gemini returned an empty response."}}

        parts = candidates[0].get("content", {}).get("parts") or []
        content = "".join(p.get("text", "") for p in parts).strip()
        if not content:
            return 502, {"error": {"message": "Gemini returned an empty response."}}

        print(f"  [DEBUG] Gemini raw response ({model}): {content[:300]}")
        parsed = _extract_json(content)
        return 200, parsed

    except urllib.error.HTTPError as e:
        raw_err = e.read().decode("utf-8", errors="replace")
        detail = raw_err
        try:
            err_json = json.loads(raw_err)
            detail = err_json.get("error", {}).get("message") or raw_err
        except Exception:
            pass

        if e.code in (401, 403):
            return e.code, {"error": {"message": f"Invalid or unauthorized Gemini API key (GEMINI_API_KEY): {detail}"}}
        if e.code == 429:
            return 429, {"error": {"message": "Gemini rate limit exceeded. Please wait a moment and try again."}}
        return e.code, {"error": {"message": f"Gemini API error ({e.code}): {detail}"}}

    except urllib.error.URLError as e:
        return 502, {"error": {"message": f"Could not reach Gemini API: {e.reason}"}}
    except json.JSONDecodeError:
        return 502, {"error": {"message": "Model returned invalid JSON. Please try scanning the image again."}}
    except Exception as e:
        return 500, {"error": {"message": f"Unexpected server error: {str(e)}"}}


class Handler(http.server.SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path == "/classify":
            self._proxy_classify()
        else:
            self.send_error(404, "Not Found")

    def _proxy_classify(self):
        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length))
        except Exception:
            self._json_error(400, "Invalid JSON request body.")
            return

        image_b64 = body.get("image", "")
        media_type = body.get("media_type", "image/jpeg")
        zip_code = body.get("zip", "").strip()

        if not image_b64:
            self._json_error(400, "No image data provided.")
            return

        system_with_zip = build_system_prompt(zip_code)

        provider = os.environ.get("AI_PROVIDER", DEFAULT_PROVIDER).strip().lower() or DEFAULT_PROVIDER
        if provider == "gemini":
            status, payload = classify_with_gemini(image_b64, media_type, system_with_zip)
            self._send_json(status, payload)
        elif provider == "huggingface":
            self._classify_huggingface(image_b64, media_type, system_with_zip)
        else:
            self._classify_ollama(image_b64, system_with_zip)

    def _classify_ollama(self, image_b64, system_with_zip):
        ollama_url = os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL).strip() or DEFAULT_OLLAMA_URL
        ollama_model = os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip() or DEFAULT_OLLAMA_MODEL

        payload = {
            "model": ollama_model,
            "messages": [
                {"role": "system", "content": system_with_zip},
                {
                    "role": "user",
                    "content": "Analyze this product image for waste sorting and return ONLY the JSON object.",
                    "images": [image_b64],
                },
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2, "num_ctx": 16384},
        }

        req = urllib.request.Request(
            ollama_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            content = data.get("message", {}).get("content", "").strip()
            if not content:
                self._json_error(502, "Ollama returned an empty response.")
                return

            print(f"  [DEBUG] Ollama raw response ({ollama_model}): {content[:300]}")
            parsed = _extract_json(content)
            self._send_json(200, parsed)

        except urllib.error.HTTPError as e:
            raw_err = e.read().decode("utf-8", errors="replace")
            if e.code == 404:
                self._json_error(404, f"Ollama model '{ollama_model}' is not installed yet. Run: ollama pull {ollama_model}")
            else:
                self._json_error(e.code, f"Ollama error ({e.code}): {raw_err}")
        except urllib.error.URLError as e:
            self._json_error(502, f"Could not reach local Ollama at {ollama_url}. Make sure Ollama is running ({e.reason}).")
        except json.JSONDecodeError:
            self._json_error(502, "Model returned invalid JSON. Please try scanning the image again.")
        except Exception as e:
            self._json_error(500, f"Unexpected server error: {str(e)}")

    def _classify_huggingface(self, image_b64, media_type, system_with_zip):
        status, payload = classify_with_huggingface(image_b64, media_type, system_with_zip)
        self._send_json(status, payload)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def _send_json(self, code, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _json_error(self, code, message):
        self._send_json(code, {"error": {"message": message}})

    def log_message(self, format, *args):
        print(f"  {self.address_string()} - {format % args}")


if __name__ == "__main__":
    provider = os.environ.get("AI_PROVIDER", DEFAULT_PROVIDER).strip().lower() or DEFAULT_PROVIDER
    print(f"EcoSort AI - local server running at http://localhost:{PORT}")
    if provider == "gemini":
        gemini_model = os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
        print(f"   Provider: Google Gemini ({gemini_model})")
    elif provider == "huggingface":
        hf_model = os.environ.get("HF_MODEL", DEFAULT_HF_MODEL).strip() or DEFAULT_HF_MODEL
        print(f"   Provider: Hugging Face ({hf_model})")
    else:
        ollama_model = os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip() or DEFAULT_OLLAMA_MODEL
        print(f"   Provider: Local Ollama ({ollama_model}) - free, no API key required")
    print(f"   Proxy endpoint: POST http://localhost:{PORT}/classify")
    print("   Press Ctrl+C to stop.\n")

    with http.server.ThreadingHTTPServer(("", PORT), Handler) as httpd:
        httpd.serve_forever()
