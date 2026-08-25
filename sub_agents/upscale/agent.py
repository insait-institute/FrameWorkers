"""UpscaleAgent — video super-resolution stage (480p → HD).

Sits AFTER the per-shot Seedance clips are concatenated into ``main.mp4`` and
BEFORE narration / subtitle burn-in, so the burned captions are rendered
natively at HD and never get upscaled-blurry::

    shots(480p) → concat → [THIS: upscale → 1080p] → narration/subtitle → final

Cost logic: generate cheap at 480p + upscale ≪ direct 1080p generation, and for
stylized content (anime / 3D / picture-book / ink) super-res is near-lossless.
(See memory ``project_video_superres_seedvr2_plan``.)

Default model = **SeedVR2** (ByteDance-Seed video super-res), **self-hosted** —
mirroring the existing self-hosted Hunyuan pattern (a FastAPI server pinned to a
SLURM GPU node, talked to over HTTP with base64 video in/out). This module is the
CLIENT + the wire contract only; the server is yours to stand up.

Backends (env ``FW_UPSCALE_BACKEND``):
  - ``seedvr_selfhost`` (DEFAULT): POST to ``$SEEDVR_ENDPOINT_URL/upscale``,
    mirroring ``HunyuanVideoService``. Zero per-call cost (your own GPU time).
  - ``fal_seedvr``: ``fal-ai/seedvr/upscale/video`` — zero-deploy, $/megapixel.
    Good for a quick one-clip quality/cost check before standing up the server.
  - ``fal_topaz``: ``fal-ai/topaz/upscale/video`` — commercial ceiling, $/s.

HTTP contract the self-host server must honor (mirrors Hunyuan ``/i2v``)::

    GET  /health             -> {"ok": true}    # false until the model is loaded
    POST /upscale  request:  {"video_b64": "<base64 mp4>",
                              "target_resolution": "1080p",  # 480p|720p|1080p|2k|4k
                              "seed": 0}
                   response: {"video_b64": "<base64 mp4>",
                              "width": 1920, "height": 1080,
                              "fps": 30, "elapsed_sec": 123.4}

The server is single-GPU-serial (like Hunyuan): one upscale at a time, others
queue. For throughput across many clips, run replicas on separate GPUs and
round-robin client-side — this module upscales ONE video per call and does not
orchestrate that. (The pipeline currently upscales the single concatenated
``main.mp4`` once; switching to per-shot-parallel upscaling is a future
optimization if wall-clock matters.)

Smoke test:

    python -m sub_agents.upscale.agent --in main.mp4 --out main_hd.mp4 --target 1080p
"""
from __future__ import annotations

import asyncio
import base64
import os
import shutil
import subprocess
from pathlib import Path
from typing import Optional, Union

import httpx

PathLike = Union[str, Path]

_DEFAULT_BACKEND = "seedvr_selfhost"
_DEFAULT_TARGET = "1080p"

# 16:9 pixel dims per target label. The pipeline is 16:9 throughout; these feed
# the upscale request's target resolution.
_RES_DIMS_16x9: dict[str, tuple[int, int]] = {
    "480p": (854, 480),
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "2k": (2560, 1440),
    "4k": (3840, 2160),
}


def resolution_to_dims(target: str, ratio: str = "16:9") -> tuple[int, int]:
    """Map a target label (``480p``/``720p``/``1080p``/``2k``/``4k``) → (w, h).

    Only 16:9 is tabulated (the pipeline's only ratio). Unknown labels fall back
    to 1080p rather than raising, so a typo degrades gracefully.
    """
    if ratio != "16:9":
        raise ValueError(f"resolution_to_dims only knows 16:9 (got {ratio!r})")
    return _RES_DIMS_16x9.get(target.strip().lower(), _RES_DIMS_16x9["1080p"])


def _ensure_env_loaded() -> None:
    """Merge repo-root ``.env`` (missing keys only) so SEEDVR_*/FAL_* are visible
    regardless of cwd — mirrors the pipeline's ARK env loading.
    """
    from inference.config.config_loader import ConfigLoader

    repo_root = Path(__file__).resolve().parents[2]
    for fname in (".env", ".env.example"):
        path = repo_root / fname
        if path.is_file():
            ConfigLoader.load_env_file(str(path), override=False)


async def run(
    video_path: PathLike,
    *,
    out_path: PathLike,
    target_resolution: Optional[str] = None,
    backend: Optional[str] = None,
    seed: int = 0,
    timeout: float = 7200.0,
) -> Path:
    """Upscale one video → ``out_path`` (HD). Returns the written path.

    ``target_resolution`` defaults to ``$FW_UPSCALE_TARGET`` (else ``1080p``);
    ``backend`` defaults to ``$FW_UPSCALE_BACKEND`` (else ``seedvr_selfhost``).
    Raises on backend/HTTP failure — the caller decides whether a failed upscale
    is fatal or should fall back to the 480p source.
    """
    _ensure_env_loaded()
    target = (target_resolution or os.environ.get("FW_UPSCALE_TARGET") or _DEFAULT_TARGET).strip()
    backend = (backend or os.environ.get("FW_UPSCALE_BACKEND") or _DEFAULT_BACKEND).strip()

    src = Path(video_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    video_bytes = src.read_bytes()

    print(
        f"[upscale] {src.name} → {target} via {backend} "
        f"({src.stat().st_size / 1e6:.2f} MB in)"
    )

    if backend == "seedvr_selfhost":
        out_bytes, meta = await _upscale_seedvr_selfhost(
            video_bytes, target_resolution=target, seed=seed, timeout=timeout,
        )
    elif backend == "fal_seedvr":
        out_bytes, meta = await _upscale_fal(
            src, model="fal-ai/seedvr/upscale/video", target_resolution=target,
        )
    elif backend == "fal_topaz":
        out_bytes, meta = await _upscale_fal(
            src, model="fal-ai/topaz/upscale/video", target_resolution=target,
        )
    else:
        raise RuntimeError(
            f"Unknown FW_UPSCALE_BACKEND={backend!r} "
            f"(expected seedvr_selfhost | fal_seedvr | fal_topaz)"
        )

    # The upscaler returns VIDEO-ONLY frames (the SeedVR2 CLI's opencv writer
    # emits mpeg4 with NO audio). Graft the ORIGINAL audio back + normalize to
    # h264 — the upscale only touches pixels, so source audio maps 1:1, and
    # Seedance foley / lip-synced dialogue is load-bearing (do NOT lose it).
    raw_path = out_path.with_suffix(".rawupscaled.mp4")
    raw_path.write_bytes(out_bytes)
    try:
        await _mux_audio_h264(raw_path, src, out_path)
    finally:
        raw_path.unlink(missing_ok=True)

    dims = ""
    if meta.get("width") and meta.get("height"):
        dims = f" {meta['width']}x{meta['height']}"
    print(f"[upscale] OK · {out_path}{dims} ({out_path.stat().st_size / 1e6:.2f} MB out)")
    return out_path


async def _has_audio(path: Path) -> bool:
    proc = await asyncio.to_thread(
        subprocess.run,
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    return "audio" in (proc.stdout or "")


async def _mux_audio_h264(upscaled_video: Path, source: Path, out_path: Path) -> None:
    """Re-encode the upscaled (video-only) clip to h264 and graft the source's
    ORIGINAL audio back (1:1 — upscale doesn't change frame count/timing). If the
    source has no audio track, just normalize the video to h264."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("[upscale] ffmpeg required to mux audio into the upscaled clip")
    has_audio = await _has_audio(source)
    cmd = ["ffmpeg", "-y", "-i", str(upscaled_video)]
    if has_audio:
        cmd += ["-i", str(source)]
    cmd += ["-map", "0:v:0"]
    if has_audio:
        cmd += ["-map", "1:a:0", "-c:a", "copy"]
    cmd += ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(out_path)]
    proc = await asyncio.to_thread(subprocess.run, cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"[upscale] audio mux / h264 normalize failed: {(proc.stderr or '')[-400:]}"
        )


# ─── backends ────────────────────────────────────────────────────────────

async def _upscale_seedvr_selfhost(
    video_bytes: bytes,
    *,
    target_resolution: str,
    seed: int,
    timeout: float,
    endpoint_url: Optional[str] = None,
) -> tuple[bytes, dict]:
    """POST base64 mp4 → self-hosted SeedVR2 FastAPI ``/upscale`` → base64 mp4.

    Mirrors ``HunyuanVideoService``: long read timeout (server runs the model
    GPU-resident and serializes requests), base64 in/out. ``SEEDVR_ENDPOINT_URL``
    is e.g. ``http://gpu-node:9300``.
    """
    endpoint = (
        endpoint_url or os.environ.get("SEEDVR_ENDPOINT_URL", "")
    ).strip().rstrip("/")
    if not endpoint:
        raise RuntimeError(
            "SEEDVR_ENDPOINT_URL is required for the seedvr_selfhost backend. "
            "Set it to the FastAPI endpoint of your running SeedVR2 server, e.g. "
            "http://gpu-node:9300 (see sub_agents/upscale/agent.py for the "
            "POST /upscale contract the server must honor)."
        )

    body = {
        "video_b64": base64.b64encode(video_bytes).decode("ascii"),
        "target_resolution": target_resolution,
        "seed": int(seed),
    }

    # 60s connect, long read (a 15s clip → 1080p is ~1-3 min on an A100/H100;
    # a full minute can be several minutes). Don't let the client time out a
    # server that's still working.
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, read=timeout)) as client:
        try:
            h = await client.get(f"{endpoint}/health", timeout=10.0)
            if h.status_code == 200 and not (h.json() or {}).get("ok", False):
                raise RuntimeError(
                    f"[upscale] SeedVR2 server {endpoint} reports not-ready "
                    f"(model still loading?) — retry once /health returns ok:true"
                )
        except httpx.HTTPError:
            # No /health (or unreachable) — fall through and let /upscale surface
            # the real error rather than masking it as a health failure.
            pass

        resp = await client.post(f"{endpoint}/upscale", json=body)
        if resp.status_code >= 400:
            raise RuntimeError(
                f"[upscale] SeedVR2 /upscale HTTP {resp.status_code}: {resp.text[:800]}"
            )
        data = resp.json()

    if not data.get("video_b64"):
        raise RuntimeError(f"[upscale] SeedVR2 response missing video_b64: {data!r}")
    return base64.b64decode(data["video_b64"]), data


async def _upscale_fal(
    src: Path,
    *,
    model: str,
    target_resolution: str,
) -> tuple[bytes, dict]:
    """Zero-deploy fal.ai upscale (quick-verify path). Uploads the local mp4 to
    fal storage, runs the model, downloads the result. Mirrors the happyhorse
    backend's fal upload/subscribe/download flow in ``pipeline.py``.

    NOTE: the exact fal argument field names (``resolution`` vs ``upscale_factor``)
    differ per model and should be confirmed against the live fal model card
    before relying on this path — the self-host backend is the production default.
    """
    api_key = os.environ.get("FAL_API_KEY")
    if not api_key:
        raise RuntimeError("fal upscale backends need FAL_API_KEY in .env")
    os.environ.setdefault("FAL_KEY", api_key)

    try:
        import fal_client
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Install `fal-client` (pip install fal-client)") from exc

    from inference.generation.fal_helpers import fal_subscribe

    video_url = await asyncio.to_thread(fal_client.upload_file, str(src))
    args = {"video_url": video_url, "resolution": target_resolution}
    result = await fal_subscribe(api_key, model, args)

    video_field = result.get("video")
    out_url = video_field.get("url") if isinstance(video_field, dict) else video_field
    if not out_url:
        raise RuntimeError(f"[upscale] fal {model} unexpected payload: {result!r}")

    async with httpx.AsyncClient(timeout=600.0) as client:
        dl = await client.get(out_url)
        dl.raise_for_status()
    return dl.content, {}


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="SeedVR2 video super-resolution smoke test")
    parser.add_argument("--in", dest="inp", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target", default=_DEFAULT_TARGET,
                        help="480p|720p|1080p|2k|4k (default 1080p)")
    parser.add_argument("--backend", default=None,
                        help="seedvr_selfhost (default) | fal_seedvr | fal_topaz")
    args = parser.parse_args()

    asyncio.run(run(
        args.inp, out_path=args.out,
        target_resolution=args.target, backend=args.backend,
    ))


if __name__ == "__main__":
    _main()
