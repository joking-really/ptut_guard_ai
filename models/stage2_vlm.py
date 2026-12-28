"""Stage 2 -- VLM Verification Engine (SmolVLM-256M-Instruct & Modal Dual Backend).

Supports switchable execution:
* "local"  -- SmolVLM-256M on CPU (~40-45s)
* "cloud"  -- SmolVLM on Modal T4 GPU (~1s)

Returns standardized JSON:
    {"suspicious": bool, "category": "cheating"|"theft"|"unauthorized",
     "confidence": float, "reason": str, "backend": str, "inference_ms": float}

Prompt is strictly byte-identical between local and cloud backends.
On any cloud failure or timeout (10s), automatically falls back to local CPU.
"""

from __future__ import annotations

import base64
import json
import logging
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

import numpy as np

import config

log = logging.getLogger("ptut.stage2")

try:
    import torch
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as _ModelClass
    except ImportError:
        try:
            from transformers import SmolVLMForConditionalGeneration as _ModelClass
        except ImportError:
            from transformers import AutoModelForVision2Seq as _ModelClass
    _HF_OK = True
except Exception:
    torch = None
    AutoProcessor = None
    _ModelClass = None
    _HF_OK = False

_MODEL_ID = config.VLM_MODEL
_VALID_CATEGORIES = ("cheating", "theft", "unauthorized")


def _default_verdict(reason: str = "VLM unavailable or degraded", backend: str = "local-cpu", inference_ms: float = 0.0) -> dict:
    return {
        "suspicious": False,
        "category": "unauthorized",
        "confidence": 0.0,
        "reason": reason,
        "backend": backend,
        "inference_ms": round(inference_ms, 1),
    }


class VLMVerifier:
    """Zero-shot candidate-verification using SmolVLM (Local CPU + Modal Cloud dual backend)."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "auto",
        backend: Optional[str] = None,
        vram_budget_gb: float = 1.5,
        max_frames: Optional[int] = None,
    ) -> None:
        self.model_path = model_path or _MODEL_ID
        self.device = device
        self.backend = (backend or config.VLM_BACKEND).strip().lower()
        self.vram_budget_gb = vram_budget_gb
        self.max_frames = max_frames if max_frames is not None else config.VLM_KEYFRAMES
        self.model = None
        self.processor = None
        self.dtype = None
        self.loaded_device = "cpu"
        self.available = False
        self.last_error = ""
        self.last_latency_ms = 0.0
        self.last_backend_used = "local-cpu"

        self._load_local()

    # ------------------------------------------------------------------ backend control
    def set_backend(self, backend: str) -> str:
        """Switch backend between 'local' and 'cloud' at runtime without restarting."""
        b = backend.strip().lower()
        if b in ("cloud", "modal", "gpu"):
            self.backend = "cloud"
        else:
            self.backend = "local"
        log.info("Stage 2 verification backend switched to: %s", self.backend)
        return self.backend

    def get_backend(self) -> str:
        return self.backend

    # ------------------------------------------------------------------ lifecycle
    def _resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        if not _HF_OK:
            return "cpu"
        if torch and torch.cuda.is_available():
            return "cuda:0"
        return "cpu"

    def _load_local(self) -> None:
        if not _HF_OK:
            self.last_error = "transformers/torch unavailable"
            log.warning(self.last_error)
            return
        dev = self._resolve_device()
        torch_dtype = torch.bfloat16 if (torch and torch.cuda.is_available()) else torch.float32
        try:
            log.info("Loading SmolVLM processor and weights from %s on %s...", self.model_path, dev)
            self.processor = AutoProcessor.from_pretrained(self.model_path)
            self.model = _ModelClass.from_pretrained(
                self.model_path,
                dtype=torch_dtype,
                device_map="auto" if dev.startswith("cuda") else None,
                low_cpu_mem_usage=True,
            )
            if dev.startswith("cuda") and hasattr(self.model, "to"):
                self.model.to("cuda")
            self.model.eval()
            self.loaded_device = dev
            self.dtype = torch_dtype
            self.available = True
            log.info("SmolVLM local model ready.")
        except Exception as exc:
            self.last_error = f"local load failed: {exc}"
            log.error(self.last_error)
            self.available = False

    def warmup(self) -> None:
        """Run a fast dummy forward pass at startup so live demo experiences no cold-start."""
        if not self.available or self.model is None or self.processor is None:
            return
        try:
            import cv2
            dummy_bgr = np.zeros((256, 256, 3), dtype=np.uint8)
            log.info("Warming up Stage 2 local model...")
            t0 = time.time()
            self._infer_local([dummy_bgr], "Warmup test. Answer strictly JSON: {\"suspicious\": false, \"reason\": \"ok\"}")
            log.info("Stage 2 warmup finished in %.2fs", time.time() - t0)
        except Exception as exc:
            log.warning("Warmup failed (non-fatal): %s", exc)

    # ------------------------------------------------------------------ inference
    def verify_suspicious_event(self, frames_list: list, prompt_text: str) -> dict:
        """Verify an anomaly candidate burst; returns standardized JSON verdict."""
        active_backend = self.backend

        if active_backend == "cloud":
            endpoint = config.VLM_ENDPOINT.strip()
            if endpoint:
                verdict = self._infer_cloud(frames_list, prompt_text, endpoint)
                if verdict is not None:
                    return verdict
                log.warning("Cloud VLM failed; falling back to local CPU verification.")

        # Local CPU inference (either configured as local or as fallback)
        return self._infer_local(frames_list, prompt_text)

    # Alias for API compatibility
    def verify(self, frames_list: list, prompt_text: str = "") -> dict:
        return self.verify_suspicious_event(frames_list, prompt_text or "Inspect this frame.")

    # ------------------------------------------------------------------ cloud path
    def _infer_cloud(self, frames_list: list, prompt_text: str, endpoint: str) -> Optional[dict]:
        """Send keyframe to Modal cloud GPU endpoint via HTTP POST."""
        import cv2

        t0 = time.time()
        try:
            # Take the most recent frame
            target_frame = frames_list[-1] if frames_list else None
            if target_frame is None:
                return None

            if isinstance(target_frame, np.ndarray):
                # Resize to 384x384 for fast cloud ingest
                small = cv2.resize(target_frame, (384, 384), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if not ok:
                    return None
                img_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            elif isinstance(target_frame, str):
                img_b64 = target_frame
            else:
                return None

            payload = json.dumps({
                "image_base64": img_b64,
                "prompt": prompt_text,
            }).encode("utf-8")

            req = urllib.request.Request(
                endpoint,
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "PTUT-Guard-AI/1.0"},
                method="POST",
            )

            timeout_s = max(1.0, float(config.VLM_CLOUD_TIMEOUT_S))
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                resp_bytes = resp.read()
                data = json.loads(resp_bytes.decode("utf-8"))

            elapsed_ms = (time.time() - t0) * 1000.0
            self.last_latency_ms = elapsed_ms
            self.last_backend_used = "modal-t4"

            # Parse and standardize return fields
            suspicious = bool(data.get("suspicious", False))
            category = str(data.get("category", "unauthorized")).lower()
            if category not in _VALID_CATEGORIES:
                category = "unauthorized"
            confidence = float(data.get("confidence", 0.9))
            reason = str(data.get("reason", "Cloud GPU verified event.")).strip()

            return {
                "suspicious": suspicious,
                "category": category,
                "confidence": confidence,
                "reason": reason,
                "backend": "modal-t4",
                "inference_ms": round(elapsed_ms, 1),
            }

        except Exception as exc:
            log.warning("Modal cloud VLM request error: %s", exc)
            return None

    # ------------------------------------------------------------------ local path
    def _infer_local(self, frames_list: list, prompt_text: str) -> dict:
        """Run SmolVLM locally on CPU with exact prompt and timing."""
        if not self.available or self.model is None or self.processor is None:
            log.debug("Local VLM skipped (unavailable)")
            return _default_verdict("Local model unavailable", backend="local-cpu")

        t0 = time.time()
        try:
            import cv2

            # Use most recent keyframe(s) up to max_frames
            burst = frames_list[-self.max_frames:] if frames_list else []
            if not burst:
                return _default_verdict("No frames supplied", backend="local-cpu")

            pil_images = []
            for f in burst:
                if isinstance(f, np.ndarray):
                    small = cv2.resize(f, (384, 384), interpolation=cv2.INTER_AREA)
                    pil_images.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))

            if not pil_images:
                return _default_verdict("No valid images", backend="local-cpu")

            messages = [
                {
                    "role": "user",
                    "content": [
                        *([{"type": "image"}] * len(pil_images)),
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]

            if hasattr(self.processor, "apply_chat_template"):
                formatted_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
            else:
                formatted_prompt = prompt_text

            inputs = self.processor(text=formatted_prompt, images=pil_images, return_tensors="pt")
            if hasattr(inputs, "to"):
                inputs = inputs.to(self.loaded_device)

            with torch.no_grad():
                gen = self.model.generate(
                    **inputs,
                    max_new_tokens=60,
                    do_sample=False,
                )

            out_text = self.processor.decode(gen[0], skip_special_tokens=True)
            elapsed_ms = (time.time() - t0) * 1000.0
            self.last_latency_ms = elapsed_ms
            self.last_backend_used = "local-cpu"

            verdict = self._parse_json(out_text)
            verdict["backend"] = "local-cpu"
            verdict["inference_ms"] = round(elapsed_ms, 1)
            return verdict

        except Exception as exc:
            self.last_error = f"local verify failed: {exc}"
            log.error(self.last_error)
            elapsed_ms = (time.time() - t0) * 1000.0
            return _default_verdict(f"Local verification error: {exc}", backend="local-cpu", inference_ms=elapsed_ms)

    # ------------------------------------------------------------------ parsing
    def _parse_json(self, text: str) -> dict:
        """Extract the first valid JSON document from model output, tolerating preamble and partial formatting."""
        import re

        clean_text = text.replace("```json", "").replace("```", "").strip()
        start = clean_text.find("{")
        end = clean_text.rfind("}")
        
        data = None
        if start != -1 and end > start:
            try:
                data = json.loads(clean_text[start : end + 1])
            except json.JSONDecodeError:
                data = None

        if isinstance(data, dict):
            suspicious = bool(data.get("suspicious", False))
            category = str(data.get("category", "unauthorized")).lower()
            if category not in _VALID_CATEGORIES:
                category = "unauthorized"
            confidence = float(data.get("confidence", 0.85 if suspicious else 0.15))
            reason = str(data.get("reason", "")).strip()
            if not reason:
                reason = "Event verified by vision-language model." if suspicious else "Event reviewed and dismissed as benign."
            return {
                "suspicious": suspicious,
                "category": category,
                "confidence": confidence,
                "reason": reason,
            }

        # Robust regex fallback when json.loads fails due to truncation or quotes
        susp_match = re.search(r'"suspicious"\s*:\s*(true|false)', clean_text, re.IGNORECASE)
        if susp_match:
            suspicious = susp_match.group(1).lower() == "true"
        else:
            suspicious = ("suspicious" in clean_text.lower() and "not suspicious" not in clean_text.lower())

        cat_match = re.search(r'"category"\s*:\s*"([^"]+)"', clean_text, re.IGNORECASE)
        category = cat_match.group(1).lower() if cat_match else ("theft" if "theft" in clean_text.lower() else "unauthorized")
        if category not in _VALID_CATEGORIES:
            category = "unauthorized"

        reason_match = re.search(r'"reason"\s*:\s*"([^"]+)"', clean_text, re.IGNORECASE)
        if reason_match:
            reason = reason_match.group(1).strip()
        else:
            reason = "Visual confirmation: suspicious activity verified." if suspicious else "Event reviewed and dismissed as benign motion."

        return {
            "suspicious": suspicious,
            "category": category,
            "confidence": 0.88 if suspicious else 0.12,
            "reason": reason,
        }

    def resources(self) -> dict:
        return {
            "model_id": self.model_path,
            "backend": self.backend,
            "available": self.available,
            "device": self.loaded_device,
            "last_latency_ms": round(self.last_latency_ms, 1),
            "last_backend_used": self.last_backend_used,
            "last_error": self.last_error,
        }