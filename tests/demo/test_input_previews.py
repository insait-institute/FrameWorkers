"""The visitor's own upload has to appear on the visitor's own page.

A guest submission is registered in the workspace with ``agent_id="user"``
and no ``step_id`` — which is precisely what ``_harvest_incremental`` skips,
since it collects what STEPS produced. So the photo/clip/recording someone
handed in reached the run page nowhere: the page showed their typed words and
the steps' products, and never the material itself. ``_stage_input_previews``
copies it next to the run's media, which also has to happen while the run is
still going, because ``uploads/`` is wiped by ``_cleanup_uploads`` when it ends.
"""
from __future__ import annotations

import importlib.util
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


@pytest.fixture
def run_id(dispatcher, tmp_path, monkeypatch):
    """A queued run with one photo and one recording, in a throwaway runs dir."""
    monkeypatch.setattr(dispatcher, "RUNS_DIR", tmp_path)
    rid = "guestrun"
    updir = dispatcher.run_dir(rid) / "uploads"
    updir.mkdir(parents=True)
    (updir / "00__IMG_0781.jpeg").write_bytes(b"\xff\xd8\xff" + b"x" * 400)
    (updir / "01__voice.m4a").write_bytes(b"audio")
    dispatcher.write_status(
        rid,
        goal="use this square as the backdrop",
        state="queued",
        uploads=[
            {"stored": "00__IMG_0781.jpeg", "name": "IMG_0781.jpeg", "mime": "image/jpeg", "size": 403},
            {"stored": "01__voice.m4a", "name": "voice.m4a", "mime": "audio/mp4", "size": 5},
        ],
    )
    return rid


def test_uploads_are_staged_beside_the_runs_media(dispatcher, run_id):
    rows = dispatcher._stage_input_previews(run_id)
    assert [r["file"] for r in rows] == [
        "media/input_00__IMG_0781.jpeg",
        "media/input_01__voice.m4a",
    ]
    # the visitor's own filename, not the de-duplicated stored name
    assert [r["name"] for r in rows] == ["IMG_0781.jpeg", "voice.m4a"]
    for r in rows:
        assert (dispatcher.run_dir(run_id) / r["file"]).is_file()


def test_the_copy_outlives_the_uploads_cleanup(dispatcher, run_id):
    """Staging at run START is the whole point: ``uploads/`` is deleted when the
    run ends, while the page it feeds is permanent."""
    rows = dispatcher._stage_input_previews(run_id)
    assert dispatcher.DELETE_UPLOADS_AFTER_RUN, "default retention assumed by this test"
    dispatcher._cleanup_uploads(run_id)
    assert not (dispatcher.run_dir(run_id) / "uploads").exists()
    assert all((dispatcher.run_dir(run_id) / r["file"]).is_file() for r in rows)


def test_staging_twice_is_idempotent(dispatcher, run_id):
    """The call sits on the run path, which retries and restarts."""
    assert dispatcher._stage_input_previews(run_id) == dispatcher._stage_input_previews(run_id)


def test_an_oversize_upload_is_listed_by_name_only(dispatcher, run_id, monkeypatch):
    monkeypatch.setattr(dispatcher, "_INPUT_PREVIEW_MAX_BYTES", 10)
    rows = dispatcher._stage_input_previews(run_id)
    assert rows[0]["file"] == ""                      # 403 bytes > the ceiling
    assert rows[0]["name"] == "IMG_0781.jpeg"         # still told to the visitor
    assert rows[1]["file"] == "media/input_01__voice.m4a"


def test_a_run_without_uploads_stages_nothing(dispatcher, tmp_path, monkeypatch):
    monkeypatch.setattr(dispatcher, "RUNS_DIR", tmp_path)
    dispatcher.write_status("kioskrun", goal="a dog", state="queued")
    assert dispatcher._stage_input_previews("kioskrun") == []
    assert not (dispatcher.run_dir("kioskrun") / "media").exists()


def test_the_page_shows_them_with_the_idea(dispatcher):
    page = dispatcher._RUN_SHELL
    assert "function inputsHtml" in page
    assert "${inputsHtml(S)}" in page                 # actually called by render()
    # beside the visitor's own words, not inside a step's artifact list
    assert page.index("What you gave us") < page.index("${inputsHtml(S)}")
