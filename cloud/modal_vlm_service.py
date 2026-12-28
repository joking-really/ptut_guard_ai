"""Modal cloud service for SmolVLM-256M verification on T4 GPU.

Deployment command:
    modal deploy cloud/modal_vlm_service.py
"""

from __future__ import annotations

import base64
import io
import json
import time
from typing import Any, Dict

import modal

# ---------------------------------------------------------------------------
# Modal App & Container Image
# ---------------------------------------------------------------------------
app = modal.App("ptut-guard-vlm")

vlm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.0.0",
        "torchvision",
        "transformers>=4.48.0",
        "accelerate",
        "pillow",
        "fastapi",
        "pydantic",
    )
)

MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"


@app.cls(
    gpu="T4",
    image=vlm_image,
    min_containers=1,          # Keeps 1 warm container ready for instantaneous response
    scaledown_window=300,      # 5 minute idle container scale-down
    timeout=60,
)
class SmolVLMService:
    @modal.enter()
    def load_model(self) -> None:
        """Load model weights and processor once when container boots."""
        import torch
        from transformers import AutoProcessor
        try:
            from transformers import AutoModelForImageTextToText as ModelCls
        except ImportError:
            from transformers import SmolVLMForConditionalGeneration as ModelCls

        print(f"Loading {MODEL_ID} on T4 GPU...")
        t0 = time.time()
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.model = ModelCls.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
        )
        self.model.eval()
        print(f"Model loaded onto CUDA in {time.time() - t0:.2f}s")

    @modal.fastapi_endpoint(method="POST")
    def verify(self, payload: dict) -> dict:
        """HTTP POST endpoint returning standardized JSON verdict and timing."""
        import torch
        from PIL import Image

        t_start = time.time()
        img_b64 = payload.get("image_base64", "")
        prompt_text = payload.get("prompt", "Inspect these surveillance frames.")

        if not img_b64:
            return {
                "suspicious": False,
                "category": "unauthorized",
                "confidence": 0.0,
                "reason": "No image data received",
                "inference_ms": 0.0,
            }

        try:
            img_bytes = base64.b64decode(img_b64)
            pil_image = Image.open(io.BytesIO(img_bytes)).convert("RGB")

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ]

            formatted_prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = self.processor(text=formatted_prompt, images=[pil_image], return_tensors="pt").to("cuda")

            input_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                gen = self.model.generate(
                    **inputs,
                    max_new_tokens=60,
                    do_sample=False,
                )

            gen_only = gen[0][input_len:]
            out_text = self.processor.decode(gen_only, skip_special_tokens=True).strip()
            elapsed_ms = (time.time() - t_start) * 1000.0

            # Extract JSON from output
            clean_text = out_text.replace("```json", "").replace("```", "").strip()
            start = clean_text.find("{")
            end = clean_text.rfind("}")
            if start != -1 and end > start:
                try:
                    data = json.loads(clean_text[start : end + 1])
                    return {
                        "suspicious": bool(data.get("suspicious", True)),
                        "category": str(data.get("category", "unauthorized")).lower(),
                        "confidence": float(data.get("confidence", 0.9)),
                        "reason": str(data.get("reason", "Verified by Modal cloud GPU.")).strip(),
                        "inference_ms": round(elapsed_ms, 1),
                    }
                except json.JSONDecodeError:
                    pass

            import re
            susp_match = re.search(r'"suspicious"\s*:\s*(true|false)', clean_text, re.IGNORECASE)
            suspicious = susp_match.group(1).lower() == "true" if susp_match else ("suspicious" in clean_text.lower() and "not suspicious" not in clean_text.lower())
            reason_match = re.search(r'"reason"\s*:\s*"([^"]+)"', clean_text, re.IGNORECASE)
            reason = reason_match.group(1).strip() if reason_match else (clean_text[:140] or "Cloud verified event.")

            return {
                "suspicious": suspicious,
                "category": "unauthorized",
                "confidence": 0.88 if suspicious else 0.12,
                "reason": reason,
                "inference_ms": round(elapsed_ms, 1),
            }

        except Exception as exc:
            elapsed_ms = (time.time() - t_start) * 1000.0
            return {
                "suspicious": False,
                "category": "unauthorized",
                "confidence": 0.0,
                "reason": f"Cloud processing error: {exc}",
                "inference_ms": round(elapsed_ms, 1),
            }
