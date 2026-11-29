"""POST /dub/fork/{job_id} (Dub Anything).

The stems route, its administrator guard and the upload flag for external
stems are covered by tests/test_dub_external_stems.py.
"""

from __future__ import annotations

import os
import uuid

import numpy as np
import pytest
import soundfile as sf

os.environ.setdefault("OMNIVOICE_MODEL", "test")


@pytest.fixture()
def client():
    from core.db import init_db
    from fastapi.testclient import TestClient
    from main import app

    init_db()
    return TestClient(app, client=("127.0.0.1", 50000))


@pytest.fixture()
def job():
    """A prepared job in the real job folder."""
    import shutil

    from services import dub_pipeline

    jid = "st" + uuid.uuid4().hex[:8]
    folder = dub_pipeline.safe_job_dir(jid)
    os.makedirs(folder)
    audio = os.path.join(folder, "audio.wav")
    sf.write(audio, np.zeros(16000 * 2, dtype="float32"), 16000)
    dub_pipeline.put_job(
        jid,
        {
            "audio_path": audio,
            "vocals_path": audio,
            "no_vocals_path": None,
            "duration": 2.0,
            "filename": "part.mp4",
            "segments": None,
            "dubbed_tracks": {},
            "scene_cuts": [],
            "external_stems": True,
            "background_separation": "skipped",
        },
    )
    yield jid
    for j in (jid, jid + "-us"):
        dub_pipeline._dub_jobs.pop(j, None)
        shutil.rmtree(dub_pipeline.safe_job_dir(j), ignore_errors=True)


def test_a_fork_is_made_once(client, job):
    res = client.post(f"/dub/fork/{job}", json={"job_id": job + "-us"})
    assert res.status_code == 200, res.text
    assert res.json() == {"job_id": job + "-us", "forked_from": job, "duration": 2.0}
    assert client.post(f"/dub/fork/{job}", json={"job_id": job + "-us"}).status_code == 409


def test_fork_ids_are_validated(client, job):
    assert client.post(f"/dub/fork/{job}", json={"job_id": "../up"}).status_code == 422
    assert client.post("/dub/fork/nojob123", json={"job_id": "nojob123-us"}).status_code == 404


def test_a_fork_requires_an_administrator(job):
    """Only the route's own guard stands between a remote caller and the fork."""
    import importlib

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()
    app.include_router(importlib.import_module("api.routers.dub_core").router)
    remote = TestClient(app, client=("198.51.100.23", 50000))
    assert remote.post(f"/dub/fork/{job}", json={"job_id": job + "-us"}).status_code == 403
