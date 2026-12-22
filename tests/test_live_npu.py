"""optimize_for_npu end to end against a local development copy of the service (dev sign-in by X-Dev-User headers, no keys), e.g. a copy
whose NPU workers are simulated:

    SENSORFORGE_E2E_URL=http://127.0.0.1:8795/optimize SENSORFORGE_E2E_NPU_MODEL=<yolox.onnx> SENSORFORGE_E2E_NPU_DATA=<coco.zip> \
        pytest -m live -s tests/test_live_npu.py

The model and data are linked into a temporary project so the download lands there."""
import os
import time

import pytest
from mcp import Client

from sensorforge_mcp.api import Config, Service
from sensorforge_mcp.server import RunBook, create_server

URL = os.environ.get("SENSORFORGE_E2E_URL")
MODEL = os.path.expanduser(os.environ.get("SENSORFORGE_E2E_NPU_MODEL", ""))
DATA = os.path.expanduser(os.environ.get("SENSORFORGE_E2E_NPU_DATA", ""))
LOG = os.environ.get("SENSORFORGE_E2E_LOG")

pytestmark = [pytest.mark.live, pytest.mark.anyio,
              pytest.mark.skipif(not (URL and MODEL and DATA), reason="SENSORFORGE_E2E_URL, _NPU_MODEL and _NPU_DATA not set")]


def out(title, text):
    block = f"\n===== {title}\n{text}\n"
    print(block, flush=True)
    if LOG:
        with open(LOG, "a") as f:
            f.write(block)


def text_of(r):
    return "\n".join(c.text for c in r.content if getattr(c, "type", "") == "text")


async def test_npu_end_to_end(tmp_path):
    proj = tmp_path / "zoo"
    proj.mkdir()
    for p in (MODEL, DATA):
        os.symlink(p, proj / os.path.basename(p))
    model, data = str(proj / os.path.basename(MODEL)), str(proj / os.path.basename(DATA))
    svc = Service(Config(url=URL.rstrip("/"), dev_user=os.environ.get("SENSORFORGE_E2E_USER", "mcp-npu-e2e"),
                         dev_org=os.environ.get("SENSORFORGE_E2E_ORG", "mcp-npu-e2e")))
    server = create_server(svc, RunBook(str(tmp_path / "home")))
    progress = []

    async def on_progress(p, total, msg):
        progress.append((p, total, msg))

    async with Client(server, read_timeout_seconds=900) as c:
        r = await c.call_tool("list_chips", {})
        out("list_chips", text_of(r))
        assert not r.is_error and "npu-accelerator" in text_of(r) and "optimize_for_npu" in text_of(r)
        r = await c.call_tool("optimize_for_npu", {"model_path": model, "data_path": data, "compute_cut": 50, "model_type": "detector",
                                                   "image_scaling": "0..255", "color_order": "bgr"}, progress_callback=on_progress)
        t = text_of(r)
        out("optimize_for_npu", t + f"\n(progress reports: {len(progress)}; last: {progress[-1][2] if progress else None})")
        assert not r.is_error, t
        rid = t.split("Submitted NPU run ")[1].split(":")[0]
        r = await c.call_tool("run_status", {"run_id": rid})
        out("run_status", text_of(r))
        t0 = time.time()
        while True:
            r = await c.call_tool("wait_for_run", {"run_id": rid, "max_wait_s": 120})
            t = text_of(r)
            if "still running" not in t or time.time() - t0 > 900:
                break
        out("wait_for_run", t)
        assert "Verdict: PASS" in t or "Verdict: TARGET MISSED" in t, t
        r = await c.call_tool("get_report", {"run_id": rid})
        out("get_report", text_of(r)[:1500])
        r = await c.call_tool("download", {"run_id": rid})
        out("download", text_of(r))
        assert not r.is_error and sorted(os.listdir(proj / "sensorforge" / rid)) == ["README.txt", "optimized.onnx", "report.md"]
        r = await c.call_tool("list_runs", {"limit": 3})
        out("list_runs", text_of(r))
        # a run stopped while it waits: its machine never starts
        r = await c.call_tool("optimize_for_npu", {"model_path": model, "data_path": data, "compute_cut": 25, "model_type": "detector",
                                                   "image_scaling": "0..255"})
        rid2 = text_of(r).split("Submitted NPU run ")[1].split(":")[0]
        r = await c.call_tool("stop_run", {"run_id": rid2})
        out("stop_run", text_of(r))
        assert "Stopped run" in text_of(r)
