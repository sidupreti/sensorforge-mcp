"""A small stand-in for the hosted service, built from its API contract and the live code's shapes.

Accounts are API keys:  sfk_team (Team plan), sfk_trial (Trial: no downloads), sfk_capped (today's cap reached),
sfk_pending (waiting for approval). Anything else is a 401.
A job's behaviour follows its model's file name: slow* runs for several polls, fail* fails, reject* is REJECTED,
evil* downloads a zip with a ../ path, link* a zip with a symbolic link, bare* a bare .tflite, opts* passes with two other
options (option 1 downloadable, option 2 not).
"""
import io
import json
import socket
import stat
import threading
import time
import uuid
import zipfile

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Mount, Route

TFLITE = b"\x1c\x00\x00\x00TFL3" + b"\x00" * 64
TARGETS = [
    dict(name="nrf54l15", description="Nordic nRF54L15 (Cortex-M33 @128 MHz). TFLite Micro + CMSIS-NN.", ram_kb=150.0,
         flash_kb=1000.0, npu=False, runtime="tflite-micro", time_target=True, time_why=None, vela=False, clock_mhz=128),
    dict(name="riscv-512k", description="Generic 32-bit RISC-V MCU, 512 KB SRAM. Reference kernels.", ram_kb=384.0,
         flash_kb=1536.0, npu=False, runtime="tflite-micro", time_target=False,
         time_why="A time per inference target is taken on Cortex-M33 chips.", vela=False),
    dict(name="cortex-m-cmsis", description="Generic Arm Cortex-M with TFLite Micro + CMSIS-NN. Set its budgets.",
         ram_kb=None, flash_kb=None, npu=False, runtime="tflite-micro", time_target=True, time_why=None, vela=False),
    dict(name="ethos-u55-128", description="Arm Ethos-U55 NPU (128 MACs/cycle).", ram_kb=None, flash_kb=None, npu=True,
         runtime="tflite-micro", time_target=False, time_why="A time per inference target is taken on Cortex-M33 chips.", vela=True),
]
TARGETS.append(dict(name="npu-accelerator", label="NPU accelerator (no memory limit)", path="npu", npu=True, vela=False, compute=True,
                    description="An NPU or AI accelerator with its own DRAM (an M.2 or PCIe module). Memory is not the limit here, compute is.",
                    compute_levels=[25, 50, 70], efforts=["thorough"], tasks=["classify", "detect"], outputs=["onnx"], time_target=False,
                    ram_kb=None, flash_kb=None))
PLANS = {"sfk_team": "team", "sfk_trial": "trial", "sfk_capped": "team", "sfk_pending": "pending"}


class Fake:
    def __init__(self):
        self.jobs = {}
        self.calls = []              # (method, path, headers)
        self.uploads = []            # what each POST /api/jobs carried
        self.max_model = 50 * 1024 * 1024
        self.limits = None               # what /api/me says of the upload limits (the service sends them since 12-05)
        self.options_asked = []          # each download's ?option= (None: the run's own result)
        self.slow_polls = 4
        self.flaky = 0                   # the next n run-status calls answer 503 (a deploy in progress)
        self.trial_runs_left = 7
        self.npu_part_size = 1000            # small parts, so a test file has several
        self.npu_parts = {}                  # upload_id -> {n: (bytes, headers)}
        self.npu_started = []                # each POST /api/npu/jobs form
        self.npu_finished = []               # each /uploaded body
        self.break_part = None               # (upload role, part n): that PUT answers 500
        self.app = Starlette(routes=[Mount("/optimize", routes=[
            Route("/api/targets", self.targets),
            Route("/api/me", self.me),
            Route("/api/jobs", self.jobs_route, methods=["GET", "POST"]),
            Route("/api/jobs/{jid}", self.job),
            Route("/api/jobs/{jid}/stop", self.stop, methods=["POST"]),
            Route("/api/jobs/{jid}/report", self.report),
            Route("/api/jobs/{jid}/download", self.download),
            Route("/api/npu/jobs", self.npu_start, methods=["POST"]),
            Route("/api/npu/jobs/{jid}/uploaded", self.npu_uploaded, methods=["POST"]),
        ]), Route("/storage/{uid}/{n}", self.npu_put, methods=["PUT"])])

    # ------------------------------------------------------------ helpers

    def who(self, request):
        h = request.headers.get("authorization", "")
        key = h[7:] if h.lower().startswith("bearer ") else None
        return key if key in PLANS else None

    def record(self, request):
        self.calls.append((request.method, request.url.path, dict(request.headers)))

    @staticmethod
    def err(status, msg):
        return JSONResponse({"error": msg}, status_code=status)

    def own(self, request):
        key = self.who(request)
        if not key:
            return None, self.err(401, "Please sign in.")
        J = self.jobs.get(request.path_params["jid"])
        if not J or J["key"] != key:
            return None, self.err(404, "no such job")
        return J, None

    # ------------------------------------------------------------ routes

    async def targets(self, request):
        self.record(request)
        return JSONResponse(TARGETS)

    async def me(self, request):
        self.record(request)
        key = self.who(request)
        if not key:
            return self.err(401, "Please sign in.")
        plan = PLANS[key]
        d = dict(org=dict(id=f"user:{key}", name=f"user:{key}", plan=plan, seats=1),
                 allowance=dict(modes=["quick"] if plan == "trial" else ([] if plan == "pending" else ["quick", "thorough"]),
                                download=plan == "team", concurrency=2),
                 month=dict(runs=len(self.jobs), quick=1, thorough=0, cpu_hours=0.1, thorough_cap=50 if plan == "team" else None),
                 billing=dict(status=None, customer=False), admin=False)
        if plan == "trial":
            d["trial"] = dict(runs_left=self.trial_runs_left, days_left=12)
        caps = dict(runs=20, optimize=10, thorough=2)
        used = dict(runs=20, optimize=10, thorough=0) if key == "sfk_capped" else dict(runs=3, optimize=1, thorough=0)
        d["day"] = dict(**used, caps=caps, next_free_at=time.time() + 3600 if key == "sfk_capped" else None)
        if self.limits:
            d["limits"] = self.limits
        return JSONResponse(d)

    async def jobs_route(self, request):
        self.record(request)
        key = self.who(request)
        if not key:
            return self.err(401, "Please sign in.")
        if request.method == "GET":
            rows = [j for j in self.jobs.values() if j["key"] == key]
            rows.sort(key=lambda j: -j["created"])
            n = int(request.query_params.get("limit", "50"))
            return JSONResponse([dict(id=j["id"], kind=j["kind"], mode=j["mode"], status=j["status"], model_name=j["model"],
                                      data_name=j["data"], created=j["created"], started=j["started"], finished=j["finished"],
                                      verdict=j["verdict"], wall_seconds=1.5, error=j["error"]) for j in rows[:n]])
        if PLANS[key] == "pending":
            return self.err(403, "Your access request is waiting for approval.")
        if key == "sfk_capped":
            return self.err(429, "Today's runs are used (20 in the last 24 hours).")
        form = await request.form(max_files=2, max_fields=16, max_part_size=4096)
        model, data = form.get("model"), form.get("data")
        fields = {k: v for k, v in form.items() if isinstance(v, str)}
        sizes = {}
        for name, f in (("model", model), ("data", data)):
            if f is not None and not isinstance(f, str):
                body = await f.read()
                sizes[name] = len(body)
        self.uploads.append(dict(fields=fields, sizes=sizes, names={k: getattr(v, "filename", None) for k, v in
                                                                   (("model", model), ("data", data)) if v is not None},
                                 client=request.headers.get("x-sf-client")))
        if model is None or "kind" not in fields or "target" not in fields:
            return self.err(422, "a job needs a model file, a kind and a chip target")
        if sizes.get("model", 0) > self.max_model:
            return self.err(413, f"{model.filename}: larger than {self.max_model // (1024 * 1024)} MB")
        if not model.filename.lower().endswith((".tflite", ".onnx", ".zip")):
            return self.err(415, "Upload a .tflite or .onnx model, or a .zip of a firmware export folder.")
        if fields["kind"] == "optimize" and data is None:
            return self.err(422, "optimize needs data")
        if fields["target"] not in {t["name"] for t in TARGETS}:
            return self.err(422, f"unknown chip target {fields['target']!r}")
        jid = uuid.uuid4().hex[:16]
        self.jobs[jid] = dict(id=jid, key=key, kind=fields["kind"], mode=fields.get("effort") if fields["kind"] == "optimize" else None,
                              status="queued", model=model.filename, data=getattr(data, "filename", None),
                              params=dict(fields), created=time.time(), started=None, finished=None, verdict=None,
                              error=None, polls=0)
        return JSONResponse(dict(id=jid, status="queued", position=1))

    # ------------------------------------------------------------ the NPU path (presigned part uploads)

    async def npu_start(self, request):
        self.record(request)
        key = self.who(request)
        if not key:
            return self.err(401, "Please sign in.")
        if PLANS[key] != "team":
            return self.err(402, "The NPU accelerator targets are part of the paid plans. Write to us to try them.")
        f = {k: v for k, v in (await request.form()).items() if isinstance(v, str)}
        self.npu_started.append(dict(f, _ctype=request.headers.get("content-type", "")))
        if f.get("macs_cut") not in ("25", "50", "70"):
            return self.err(422, "Compute reduction: 25, 50, 70 (% fewer multiply-accumulates)")
        if not f.get("model_name", "").lower().endswith((".onnx", ".tflite")):
            return self.err(415, "The model: a float .onnx file (weights inside the file) or a .tflite file.")
        jid = uuid.uuid4().hex[:16]
        ups = {}
        for role in ("model", "data", "test_data"):
            if not f.get(f"{role}_name"):
                continue
            size, ps = int(f[f"{role}_bytes"]), self.npu_part_size
            n = max(1, -(-size // ps)); uid = f"up-{role}-{jid}"
            self.npu_parts[uid] = {}
            base = f"{request.url.scheme}://{request.url.netloc}"
            ups[role] = dict(key=f"in/{role}/{f[role + '_name']}", upload_id=uid, part_size=ps, parts=n, size=size,
                             urls=[f"{base}/storage/{uid}/{k}" for k in range(1, n + 1)], expires=time.time() + 86400)
        self.jobs[jid] = dict(id=jid, key=key, kind="npu", mode="thorough", status="uploading", model=f["model_name"], data=f.get("data_name"),
                              params=dict(kind="npu", target=f.get("target"), macs_cut=float(f["macs_cut"]), task=f.get("task", "auto")),
                              created=time.time(), started=None, finished=None, verdict=None, error=None, polls=0, uploads=ups)
        return JSONResponse(dict(id=jid, uploads=ups))

    async def npu_put(self, request):
        uid, n = request.path_params["uid"], int(request.path_params["n"])
        if uid not in self.npu_parts:
            return Response(status_code=403)
        if self.break_part and uid.startswith(f"up-{self.break_part[0]}-") and n == self.break_part[1]:
            return Response("broken", status_code=500)
        body = await request.body()
        self.npu_parts[uid][n] = (body, dict(request.headers))
        import hashlib
        return Response(status_code=200, headers={"ETag": '"' + hashlib.md5(body).hexdigest() + '"'})

    async def npu_uploaded(self, request):
        self.record(request)
        J, e = self.own(request)
        if e:
            return e
        if J["status"] != "uploading":
            return self.err(409, "this job is not waiting for its upload")
        body = await request.json()
        self.npu_finished.append(body)
        import hashlib
        for role, u in J["uploads"].items():
            b = body.get(role) or {}
            got = self.npu_parts.get(u["upload_id"], {})
            if b.get("upload_id") != u["upload_id"] or len(got) != u["parts"]:
                return self.err(422, f"{role}: the upload is not complete ({len(got)} of {u['parts']} parts arrived)")
            for p in b.get("parts") or []:
                if p.get("etag") and p["etag"].strip('"') != hashlib.md5(got[p["n"]][0]).hexdigest():
                    return self.err(422, f"{role}: part {p['n']} arrived damaged; send the file again")
            J.setdefault("bytes", {})[role] = sum(len(v[0]) for v in got.values())
        J["status"] = "queued_remote"
        return JSONResponse(dict(id=J["id"], status="queued_remote"))

    def advance(self, J):
        J["polls"] += 1
        m = J["model"]
        if J["kind"] == "npu":
            if J["status"] == "queued_remote":
                J.update(status="remote", started=time.time())
            elif J["status"] == "remote" and not m.startswith("slow"):
                J.update(status="done", finished=time.time(), verdict="TARGET MISSED" if m.startswith("miss") else "PASS")
            return
        if J["status"] in ("done", "failed", "stopped"):
            return
        if J["polls"] == 1:
            J.update(status="running", started=time.time())
            return
        if m.startswith("slow") and J["polls"] < self.slow_polls:
            return
        J["finished"] = time.time()
        if m.startswith("fail"):
            J.update(status="failed", error="the model could not be read: no subgraph")
            return
        J["status"] = "done"
        if J["kind"] == "fit":
            J["verdict"] = "runs as is"
        elif m.startswith("reject"):
            J["verdict"] = "REJECTED: no plan met the accuracy limit"
        else:
            J["verdict"] = "PASS"

    def summary(self, J):
        if J["status"] != "done":
            return {}
        if J["kind"] == "npu":
            miss = J["verdict"] == "TARGET MISSED"
            return dict(verdict=J["verdict"], kind="npu", compute=True, task="detection", metric="AP@[.5:.95]",
                        before=dict(accuracy=0.4033, macs=13_343_000_000, params=8_968_255, onnx_bytes=35_858_002, label="your file"),
                        after=dict(accuracy=0.3851, macs=8_100_000_000 if miss else 6_600_000_000, params=4_400_000, onnx_bytes=17_700_000),
                        accuracy_samples=2000, accuracy_runtime="onnxruntime 1.26.0", test_split="your test set",
                        macs_cut_asked=J["params"]["macs_cut"], machine="c7i.4xlarge", ok=True, advice=[], warnings=[],
                        headline=("TARGET MISSED: 39.3% less compute" if miss else "PASS: 50.5% less compute") +
                        " (multiply-accumulates), -1.82 pts AP@[.5:.95].",
                        download_notes=None, changes=["Color order: BGR.", "This run had a CPU machine (c7i.4xlarge, 16 vCPUs)."])
        if J["kind"] == "fit":
            return dict(verdict=J["verdict"], rows=[dict(target=J["params"]["target"], verdict="runs as is", arena_bytes=24640,
                                                         file_bytes=47616, lossless=20800, ram_build=None)],
                        ops=["CONV_2D"], advice=["A note from the service."], ok=True)
        if J["kind"] == "lossless":
            return dict(verdict="PASS", before=dict(ram=24640, flash=47616, label="your file"),
                        after=dict(ram=20800, flash=33928), ram_build=None, steps=["a step"],
                        changes=["Inputs and outputs: the same as your file's."], warnings=[], advice=[], ok=True)
        ok = J["verdict"] == "PASS"
        extra = {}
        if J["model"].startswith("opts"):
            extra = dict(options_intro="Files this run also measured on your test data.",
                         options=[dict(n=1, ram=12000, flash=30000, accuracy=0.9301, miss="Same outputs as your file.", download="/x/1.zip"),
                                  dict(n=2, ram=9000, flash=20000, accuracy=0.9010, miss="2.0 points over your accuracy limit.")])
        return dict(extra, verdict=J["verdict"], before=dict(ram=24640, flash=47616, accuracy=0.9310, label="your file"),
                    after=dict(ram=14500 if ok else None, flash=14200 if ok else None, accuracy=0.9285 if ok else None),
                    ram_measured=True, ram_build=None, task="classification", accuracy_runtime="TensorFlow Lite Micro",
                    accuracy_samples=4874, warnings=["w1", "w2", "w3", "w4"], advice=[] if ok else ["Raise the accuracy limit to 2 points."],
                    plan=None, changes=["Weights at 4 bits in two layers."] if ok else [],
                    refusal=None if ok else dict(advice="The smallest model within 1 point needs 30 KB."), ok=ok)

    async def job(self, request):
        self.record(request)
        if self.flaky > 0:
            self.flaky -= 1
            return Response("upstream restarting", status_code=503)
        J, e = self.own(request)
        if e:
            return e
        self.advance(J)
        plan = PLANS[J["key"]]
        s = self.summary(J)
        if s.get("options"):            # as the service sends them: outcomes, and whether each has a download (no server path)
            s = dict(s, options=[dict({k: v for k, v in o.items() if k != "download"}, has_download=bool(o.get("download"))) for o in s["options"]])
        return JSONResponse(dict(
            id=J["id"], kind=J["kind"], mode=J["mode"], status=J["status"], position=1 if J["status"] == "queued" else None,
            model=J["model"], data=J["data"], created=J["created"], started=J["started"], finished=J["finished"],
            verdict=J["verdict"], error=J["error"],
            log=(["Optimizing (45%), on a CPU machine."] if J["status"] == "remote" else ["Waiting for a machine."] if J["status"] == "queued_remote"
                 else []) if J["kind"] == "npu" else ["step one", "| a | table |", "search: step 3 of 10"],
            usage=dict(cpu_seconds=1.0, wall_seconds=1.5, peak_rss_mb=100.0), params=J["params"], summary=s,
            has_report=J["status"] == "done", has_pdf=False,
            has_download=J["status"] == "done" and J["kind"] != "fit" and J["verdict"] in ("PASS", "TARGET MISSED"),
            may_download=plan == "team"))

    async def stop(self, request):
        self.record(request)
        J, e = self.own(request)
        if e:
            return e
        if J["status"] in ("queued", "running", "uploading", "queued_remote", "remote"):
            J["status"] = "stopped"
            return JSONResponse(dict(stopped=True))
        return JSONResponse(dict(stopped=False))

    async def report(self, request):
        self.record(request)
        J, e = self.own(request)
        if e:
            return e
        if J["status"] != "done":
            return self.err(404, "no report for this job")
        return PlainTextResponse(f"# Report for {J['id']}\n\n**{J['verdict']}**\n", media_type="text/markdown")

    async def download(self, request):
        self.record(request)
        J, e = self.own(request)
        if e:
            return e
        if PLANS[J["key"]] != "team":
            return self.err(402, "Downloading the optimized model is part of the paid plans; the trial shows the full report.")
        opt = request.query_params.get("option")
        self.options_asked.append(opt)
        if opt is not None:
            o = next((o for o in self.summary(J).get("options") or [] if str(o["n"]) == opt and o.get("download")), None)
            if o is None:
                return self.err(404, "this job has no such option")
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr("optimized_tflm.tflite", TFLITE)
                z.writestr("c/model_data.cc", "const unsigned char g_model_data[] = {0x1c};\n")
            base = J["model"].rsplit(".", 1)[0]
            return Response(buf.getvalue(), media_type="application/zip",
                            headers={"content-disposition": f'attachment; filename="{base}_sensorforge_option_{opt}.zip"'})
        if J["status"] != "done" or J["kind"] == "fit" or J["verdict"] not in ("PASS", "TARGET MISSED"):
            return self.err(404, "this job produced no file to download")
        m = J["model"]
        if J["kind"] == "npu":
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr("optimized.onnx", b"\x08\x08onnx-stand-in")
                z.writestr("report.md", "# NPU optimization: PASS\n")
                z.writestr("README.txt", "Files in this download\n")
            base = m.rsplit(".", 1)[0]
            return Response(buf.getvalue(), media_type="application/zip",
                            headers={"content-disposition": f'attachment; filename="{base}_sensorforge_npu.zip"'})
        if m.startswith("bare"):
            return Response(TFLITE, media_type="application/octet-stream",
                            headers={"content-disposition": 'attachment; filename="bare_model_lossless.tflite"'})
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            name = "model_lossless.tflite" if J["kind"] == "lossless" else "optimized_tflm.tflite"
            z.writestr(name, TFLITE)
            if J["kind"] == "optimize":
                z.writestr("optimized_litert.tflite", TFLITE)
            z.writestr("c/model_data.cc", "const unsigned char g_model_data[] = {0x1c};\n")
            z.writestr("c/model_data.h", "#pragma once\n")
            z.writestr("c/model_ops.h", "#pragma once\n")
            z.writestr("c/INTEGRATION.md", "# Integration\n")
            z.writestr("lossless.md" if J["kind"] == "lossless" else "report.md", "# Report\n")
            exe = zipfile.ZipInfo("c/run.sh")
            exe.external_attr = (stat.S_IFREG | 0o755) << 16
            z.writestr(exe, "#!/bin/sh\necho never run\n")
            if m.startswith("evil"):
                z.writestr("../evil.txt", "outside")
            if m.startswith("link"):
                li = zipfile.ZipInfo("c/link")
                li.external_attr = (stat.S_IFLNK | 0o777) << 16
                z.writestr(li, "/etc/passwd")
        base = m.rsplit(".", 1)[0]
        return Response(buf.getvalue(), media_type="application/zip",
                        headers={"content-disposition": f'attachment; filename="{base}_{J["kind"]}.zip"'})


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Running:
    """The fake on a real localhost port, in a thread."""

    def __init__(self):
        self.fake = Fake()
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}/optimize"
        self.server = uvicorn.Server(uvicorn.Config(self.fake.app, host="127.0.0.1", port=self.port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        t0 = time.time()
        while not self.server.started:
            if time.time() - t0 > 10:
                raise RuntimeError("fake service did not start")
            time.sleep(0.02)
        return self

    def __exit__(self, *a):
        self.server.should_exit = True
        self.thread.join(5)


if __name__ == "__main__":
    with Running() as r:
        print(json.dumps(dict(url=r.url)), flush=True)
        while True:
            time.sleep(1)
