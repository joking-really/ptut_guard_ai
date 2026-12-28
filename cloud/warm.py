"""Modal endpoint warming script.

POSTs a small dummy image every 20 seconds to keep the Modal container warm
and prints round-trip time. Run 5 minutes before demonstration and leave running.

Usage:
    python cloud/warm.py [endpoint_url]
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request

import numpy as np
try:
    import cv2
except ImportError:
    cv2 = None

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config


def make_dummy_b64() -> str:
    # 256x256 test image
    if cv2 is not None:
        img = np.zeros((256, 256, 3), dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", img)
        return base64.b64encode(buf.tobytes()).decode("ascii")
    else:
        from PIL import Image
        img = Image.new("RGB", (256, 256), color=(0, 0, 0))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        return base64.b64encode(buf.getvalue()).decode("ascii")


def ping_endpoint(url: str, img_b64: str) -> None:
    t0 = time.time()
    payload = json.dumps({
        "image_base64": img_b64,
        "prompt": "Warmup ping. Answer strictly JSON: {\"suspicious\": false, \"reason\": \"ok\"}",
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "PTUT-Warmup/1.0"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            rtt_ms = (time.time() - t0) * 1000.0
            print(f"[{time.strftime('%H:%M:%S')}] WARM PING OK | RTT: {rtt_ms:6.1f} ms | Server inference: {data.get('inference_ms', 0):6.1f} ms | {data.get('reason')}")
    except urllib.error.HTTPError as exc:
        print(f"[{time.strftime('%H:%M:%S')}] HTTP ERROR {exc.code}: {exc.reason}")
    except Exception as exc:
        print(f"[{time.strftime('%H:%M:%S')}] ERROR: {exc}")


def main() -> None:
    url = sys.argv[1] if len(sys.argv) > 1 else config.VLM_ENDPOINT
    if not url:
        print("Error: No endpoint URL specified. Pass as arg or set PTUT_VLM_ENDPOINT env var.")
        print("Example: python cloud/warm.py https://<your-workspace>--ptut-guard-vlm-smolvlmservice-verify.modal.run")
        sys.exit(1)

    print(f"Target Modal Endpoint: {url}")
    print("Generating test payload...")
    img_b64 = make_dummy_b64()
    print("Starting continuous warm loop (every 20s). Press Ctrl+C to stop.\n")

    while True:
        ping_endpoint(url, img_b64)
        try:
            time.sleep(20)
        except KeyboardInterrupt:
            print("\nWarming stopped.")
            break


if __name__ == "__main__":
    main()
