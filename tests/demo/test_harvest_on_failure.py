"""A run that FAILED partway must still hand the visitor what it drew.

The booth's whole point is that someone who scans the QR code leaves with
something. Before this, the failure branch wrote ``{"video": None,
"stills": []}`` even though the anchors and storyboard sheets were already on
disk — the visitor saw an English error string and a list of step names, and
had to know to tap a collapsed step to find the pictures.
"""
from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

_DEMO = Path(__file__).resolve().parents[2] / "demo"


@pytest.fixture(scope="module")
def dispatcher():
    sys.path.insert(0, str(_DEMO))
    spec = importlib.util.spec_from_file_location("dispatcher", _DEMO / "dispatcher.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dispatcher"] = mod          # dataclasses need the module registered
    spec.loader.exec_module(mod)
    yield mod
    sys.modules.pop("dispatcher", None)
    sys.path.remove(str(_DEMO))


class _Slot:
    """A run that drew two storyboard sheets and one identity anchor."""

    files = [
        {"filename": "step_2_img_sh_001_storyboard.png", "path": "/w/a.png", "mime": "image/png"},
        {"filename": "step_2_img_sh_002_storyboard.png", "path": "/w/b.png", "mime": "image/png"},
        {"filename": "step_2_img_grandpa_anchor.png", "path": "/w/c.png", "mime": "image/png"},
    ]

    def workspace_files(self):
        return list(self.files)

    def download(self, path, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"PNG")
        return True


class _SlotWithFilm(_Slot):
    def workspace_files(self):
        return super().workspace_files() + [
            {"filename": "compositor_final.mp4", "path": "/w/v.mp4", "mime": "video/mp4"}
        ]


@pytest.fixture
def run_id(dispatcher):
    rid = "_pytest_harvest"
    yield rid
    shutil.rmtree(dispatcher.run_dir(rid), ignore_errors=True)


def test_failed_run_still_yields_its_storyboards(dispatcher, run_id):
    out = dispatcher._harvest(_Slot(), run_id, with_video=False)
    assert out["video"] is None
    assert len(out["stills"]) == 2, out          # the two sheets…
    assert not any("anchor" in s for s in out["stills"])  # …not the identity cards


def test_successful_run_still_yields_the_film(dispatcher, run_id):
    """Regression: the ``with_video`` flag was first named ``video``, which the
    function's own ``video: Optional[str] = None`` local then shadowed — so the
    gate read None and NO run harvested its film."""
    out = dispatcher._harvest(_SlotWithFilm(), run_id, with_video=True)
    assert out["video"] == "media/film.mp4"
    assert len(out["stills"]) == 2


def test_the_failure_page_shows_them(dispatcher):
    page = dispatcher._RUN_SHELL
    assert "here is what it had already drawn" in page
    # rendered ABOVE the error line, not buried under a collapsed step
    assert page.index("here is what it had already drawn") < page.index("unknown error")
