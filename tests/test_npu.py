"""optimize_for_npu and the NPU accelerator's runs, through the MCP SDK's in-memory client, against the fake service (its NPU endpoints
and a storage stand-in for the presigned part uploads)."""
import hashlib
import io
import json
import os
import zipfile

import pytest

from fake_service import Running
from test_tools import INTERNALS, call, client

pytestmark = pytest.mark.anyio


@pytest.fixture(scope="module")
def service():
    with Running() as r:
        yield r


def coco_zip(path, with_json=True):
    with zipfile.ZipFile(path, "w") as z:
        for split in ("train", "val"):
            if with_json:
                z.writestr(f"d/{split}/annotations.json", json.dumps({"images": [{"id": 1, "file_name": "a.jpg", "width": 4, "height": 4}],
                                                                       "annotations": [], "categories": [{"id": 1, "name": "x"}]}))
            z.writestr(f"d/{split}/images/a.jpg", b"\xff\xd8\xff" + os.urandom(1200))
    return str(path)


@pytest.fixture
def npu_project(tmp_path):
    d = tmp_path / "zoo"
    d.mkdir()
    (d / "yolox.onnx").write_bytes(b"\x08\x07" + os.urandom(2500))           # 3 parts of 1,000 bytes at the fake's part size
    (d / "miss_yolox.onnx").write_bytes(b"\x08\x07" + os.urandom(900))
    (d / "slow_yolox.onnx").write_bytes(b"\x08\x07" + os.urandom(900))
    (d / "model.zip").write_bytes(b"PK\x03\x04" + os.urandom(100))
    coco_zip(d / "coco.zip")
    coco_zip(d / "nojson.zip", with_json=False)
    return d


async def test_list_chips_points_npu_targets_to_their_tool(service, tmp_path):
    async with client(service, tmp_path) as c:
        r, t = await call(c, "list_chips")
        line = next(l for l in t.splitlines() if l.startswith("- npu-accelerator"))
        assert "optimize_for_npu" in line and "'light' (25%), 'medium' (50%), 'high' (70%)" in line and "no memory budget" in line


@pytest.mark.parametrize("tool,args", [("optimize", {"data_path": "DATA", "chip": "npu-accelerator"}),
                                       ("lossless", {"chip": "npu-accelerator"}),
                                       ("check_fit", {"chips": ["npu-accelerator"]})])
async def test_microcontroller_tools_send_npu_chips_to_optimize_for_npu(service, tmp_path, npu_project, tool, args):
    model = os.path.join(os.path.dirname(__file__), "data", "tiny_int8.tflite")
    args = {k: (str(npu_project / "coco.zip") if v == "DATA" else v) for k, v in args.items()}
    async with client(service, tmp_path) as c:
        n = len(service.fake.uploads)
        r, t = await call(c, tool, dict(model_path=model, **args))
        assert r.is_error and "optimize_for_npu" in t and "NPU accelerator" in t
        assert len(service.fake.uploads) == n                       # nothing sent


async def test_optimize_for_npu_uploads_in_parts_then_waits_and_downloads(service, tmp_path, npu_project):
    f = service.fake
    async with client(service, tmp_path) as c:
        r, t = await call(c, "optimize_for_npu", dict(model_path=str(npu_project / "yolox.onnx"), data_path=str(npu_project / "coco.zip"),
                                                      compute_cut=50, model_type="detector", image_scaling="0..255", color_order="bgr"))
        assert not r.is_error, t
        rid = t.split("Submitted NPU run ")[1].split(":")[0]
        assert "at least 50% fewer multiply-accumulates" in t and "8 hours 10 minutes" in t and f'wait_for_run("{rid}")' in t
        # the start form: settings and the files' names and sizes, never their bytes
        form = f.npu_started[-1]
        assert {k: form[k] for k in ("target", "effort", "macs_cut", "task", "norm", "channel_order")} == dict(
            target="npu-accelerator", effort="thorough", macs_cut="50", task="detect", norm="zero_255", channel_order="bgr")
        assert form["model_name"] == "yolox.onnx" and int(form["model_bytes"]) == os.path.getsize(npu_project / "yolox.onnx")
        J = f.jobs[rid]
        for role, path in (("model", npu_project / "yolox.onnx"), ("data", npu_project / "coco.zip")):
            parts = f.npu_parts[J["uploads"][role]["upload_id"]]
            assert len(parts) == J["uploads"][role]["parts"] and b"".join(parts[n][0] for n in sorted(parts)) == path.read_bytes()
            for body, headers in parts.values():
                assert "authorization" not in {k.lower() for k in headers}      # the key never goes to the storage links
        assert J["uploads"]["model"]["parts"] == 3
        done = f.npu_finished[-1]
        assert [p["n"] for p in done["model"]["parts"]] == [1, 2, 3] and all(p["etag"] for p in done["model"]["parts"])
        # waiting, then the result
        r, t = await call(c, "run_status", {"run_id": rid})
        assert "Status: waiting for a machine" in t or "Status: running" in t, t
        r, t = await call(c, "wait_for_run", {"run_id": rid, "max_wait_s": 30})
        assert not r.is_error and "Verdict: PASS" in t and "Compute (multiply-accumulates per inference)" in t
        assert "13.34 G" in t and "6.60 G" in t and "-51%" in t and "-1.82 pts" in t and "Measured by running the ONNX file on 2,000 test samples" in t
        assert "Color order: BGR." in t and "c7i.4xlarge" in t and f'download("{rid}")' in t
        assert not INTERNALS.search(t), INTERNALS.search(t).group(0)
        r, t = await call(c, "download", {"run_id": rid})
        assert not r.is_error, t
        dest = npu_project / "sensorforge" / rid
        assert sorted(os.listdir(dest)) == ["README.txt", "optimized.onnx", "report.md"]
        assert "same inputs and outputs as yours" in t and "NPU's own compiler" in t
        r, t = await call(c, "list_runs")
        assert "Optimize for NPU (thorough)" in t


async def test_target_missed_still_gives_its_file(service, tmp_path, npu_project):
    async with client(service, tmp_path) as c:
        r, t = await call(c, "optimize_for_npu", dict(model_path=str(npu_project / "miss_yolox.onnx"), data_path=str(npu_project / "coco.zip"),
                                                      compute_cut=70, model_type="detector", image_scaling="0..255"))
        rid = t.split("Submitted NPU run ")[1].split(":")[0]
        assert "channel_order" not in service.fake.npu_started[-1]           # auto: not sent
        r, t = await call(c, "wait_for_run", {"run_id": rid, "max_wait_s": 30})
        assert "Verdict: TARGET MISSED" in t and f'download("{rid}")' in t


@pytest.mark.parametrize("args,words", [
    (dict(model_path="model.zip", data_path="coco.zip", image_scaling="0..255"), "not a .zip"),
    (dict(model_path="yolox.onnx", data_path="coco.zip"), "image_scaling"),
    (dict(model_path="yolox.onnx", data_path="coco.zip", image_scaling="0..255", color_order="bgr"), "model_type='detector'"),
    (dict(model_path="yolox.onnx", data_path="nojson.zip", image_scaling="0..255", model_type="detector"), "COCO-style json"),
    (dict(model_path="yolox.onnx", data_path="coco.zip", image_scaling="0..255", chip="nrf54l15"), "not an NPU accelerator target"),
    (dict(model_path="yolox.onnx", data_path="coco.zip", image_scaling="0..255", compute_cut=40), "compute_cut"),
])
async def test_refused_before_anything_is_uploaded(service, tmp_path, npu_project, args, words):
    args = {k: (str(npu_project / v) if k.endswith("_path") else v) for k, v in args.items()}
    async with client(service, tmp_path) as c:
        n = len(service.fake.npu_started)
        r, t = await call(c, "optimize_for_npu", args)
        assert r.is_error and words in t, t
        assert len(service.fake.npu_started) == n


async def test_a_part_that_will_not_upload_stops_the_run(service, tmp_path, npu_project):
    f = service.fake
    f.break_part = ("data", 1)
    try:
        async with client(service, tmp_path) as c:
            r, t = await call(c, "optimize_for_npu", dict(model_path=str(npu_project / "yolox.onnx"), data_path=str(npu_project / "coco.zip"),
                                                          image_scaling="0..255", model_type="detector"))
        assert r.is_error and "part 1 of" in t and "was stopped" in t, t
        rid = t.split("The run ")[1].split(" ")[0]
        assert f.jobs[rid]["status"] == "stopped"
    finally:
        f.break_part = None


async def test_npu_runs_outside_the_plan_say_so(service, tmp_path, npu_project):
    async with client(service, tmp_path, key="sfk_trial") as c:
        r, t = await call(c, "optimize_for_npu", dict(model_path=str(npu_project / "yolox.onnx"), data_path=str(npu_project / "coco.zip"),
                                                      image_scaling="0..255"))
        assert r.is_error and "paid plans" in t


async def test_a_storage_link_that_is_not_https_is_not_used(tmp_path):
    from sensorforge_mcp.api import Config, NpuUpload, Service, ServiceError
    up = NpuUpload(Service(Config(url="https://sensorforge.dev/optimize", key="sfk_x")))
    with pytest.raises(ServiceError):
        up.check_link("http://evil.example/part/1", up.svc.config.url)
    up.check_link("https://bucket.s3.amazonaws.com/k?X-Amz-Signature=1", up.svc.config.url)



def test_the_service_verdict_words_and_the_accuracy_warning():
    from sensorforge_mcp import fmt
    j = dict(kind="npu", status="done", verdict="cut_reached", summary=dict(
        verdict="cut_reached", verdict_text="Cut reached (51.9% fewer MACs)", accuracy_warning=True,
        headline="Cut reached (51.9% fewer MACs) · AP@[.5:.95] 51.74% → 5.53% (-46.21 pts).",
        accuracy_hint="Accuracy dropped 46.21 points. A longer run or more training data usually recovers most of it.",
        before=dict(macs=24.44e9, accuracy=0.5174), after=dict(macs=11.76e9, accuracy=0.0553), metric="AP@[.5:.95]"))
    t = fmt.npu_result(j)
    assert t.startswith("Verdict: Cut reached (51.9% fewer MACs)\nCut reached (51.9% fewer MACs) · AP@[.5:.95] 51.74% → 5.53%")
    assert "Warning: Accuracy dropped 46.21 points." in t
    j["summary"].update(accuracy_warning=False, accuracy_hint=None)
    assert "Warning:" not in fmt.npu_result(j)



def test_review_c6_m1_a_finished_npu_run_is_never_sent_back_to_retry():
    """The service names an NPU run that ships a file cut_reached / target_missed: the next step is download, not 'fix and run again'."""
    from sensorforge_mcp import fmt
    for v in ("cut_reached", "target_missed", "PASS", "TARGET MISSED: 38.0% fewer MACs"):
        j = dict(id="r1", kind="npu", status="done", verdict=v, has_download=True, summary=dict(verdict=v))
        assert fmt.outcome(j) == "pass", v
        n = fmt.next_step(j)
        assert "download(" in n and "again" not in n, (v, n)
    j = dict(id="r2", kind="npu", status="done", verdict="FAILED: internal error", summary=dict(verdict="FAILED: internal error"))
    assert fmt.outcome(j) == "failed"


def test_review_c6_m2_the_npu_tool_names_nanodet():
    import inspect
    from sensorforge_mcp import server
    assert "NanoDet" in inspect.getsource(server)


async def test_sid_1223_the_compute_reduction_by_name(service, tmp_path, npu_project):
    """(service, Sid 12-23) light / medium / high for at least 25 / 50 / 70% fewer multiply-accumulates: the tool takes the name or the number,
    sends the service the number (every release takes it) and says the name first; another word is refused before anything uploads."""
    f = service.fake
    async with client(service, tmp_path) as c:
        r, t = await call(c, "optimize_for_npu", dict(model_path=str(npu_project / "yolox.onnx"), data_path=str(npu_project / "coco.zip"),
                                                      compute_cut="high", model_type="detector", image_scaling="0..255"))
        assert not r.is_error, t
        assert f.npu_started[-1]["macs_cut"] == "70" and "High (at least 70% fewer multiply-accumulates)" in t
        rid = t.split("Submitted NPU run ")[1].split(":")[0]
        r, t = await call(c, "wait_for_run", {"run_id": rid, "max_wait_s": 30})
        assert "Compute reduction: High (at least 70% fewer multiply-accumulates)." in t, t
        n = len(f.npu_started)
        r, t = await call(c, "optimize_for_npu", dict(model_path=str(npu_project / "yolox.onnx"), data_path=str(npu_project / "coco.zip"),
                                                      compute_cut="extreme", model_type="detector", image_scaling="0..255"))
        assert r.is_error and len(f.npu_started) == n


def test_sid_1223_the_level_words_and_the_accuracy_row_as_the_page_says_them():
    from sensorforge_mcp import fmt
    assert [fmt.level_words(v) for v in (25, "50", 70.0)] == ["Light (at least 25% fewer multiply-accumulates)",
                                                             "Medium (at least 50% fewer multiply-accumulates)",
                                                             "High (at least 70% fewer multiply-accumulates)"]
    assert fmt.level_words(37.5) == "at least 37.5% fewer multiply-accumulates" and fmt.level_words(None) is None
    words = "2,000 of your 5,000 test photos (a random sample)"
    s = dict(verdict="cut_reached", verdict_text="Cut reached (51.1% fewer MACs)", macs_cut_asked=50.0, metric="AP@[.5:.95]", metric_label="COCO AP",
             headline="Cut reached (51.1% fewer MACs) · Accuracy 33.45% → 27.69% (COCO AP, -5.77 pts).",
             before=dict(macs=3.21e9, accuracy=0.3345), after=dict(macs=1.57e9, accuracy=0.2769), accuracy_runtime="onnxruntime 1.26.0",
             accuracy_samples=2000, test_split="your test set, 2,000 of its 5,000 photos (a fixed random pick: the time budget)",
             accuracy_samples_words=words)
    t = fmt.npu_result(dict(kind="npu", status="done", verdict="cut_reached", params=dict(macs_cut=50.0, compute_level="medium"), summary=s))
    assert t.startswith("Verdict: Cut reached (51.1% fewer MACs)\nCompute reduction: Medium (at least 50% fewer multiply-accumulates).\n")
    assert "| Accuracy (COCO AP) | 33.45% | 27.69% | -5.76 pts |" in t and f"|\nMeasured by running the ONNX file on {words}.\n" in t
    assert "onnxruntime" not in t and "AP@" not in t and "float ONNX" not in t and "fixed random pick" not in t
    # an older service (no metric_label, no words): the label from its metric, its sample count and split
    for k in ("metric_label", "accuracy_samples_words"):
        s.pop(k)
    old = fmt.npu_result(dict(kind="npu", status="done", summary=dict(s, metric="top-1 accuracy", test_split="your test set")))
    assert "| Accuracy (top-1) |" in old and "Measured by running the ONNX file on 2,000 test samples (your test set)." in old
    assert [fmt.metric_label(dict(metric=m)) for m in ("mask AP@[.5:.95]", "keypoint AP@[.5:.95] (OKS)", "face AP@0.5", "mIoU", "macro F1")] == \
        ["mask AP", "keypoint AP", "face AP", "mIoU", "macro F1"]
