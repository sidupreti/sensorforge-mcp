"""Compact text for the agent: the verdict line, the before -> after table, the next step. No raw JSON."""
from __future__ import annotations

import time

KIND = {"fit": "Check fit", "lossless": "Lossless", "optimize": "Optimize"}
FINAL = ("done", "failed", "stopped", "unsupported", "refused")
MAX_LINE = 400
# how long a run usually takes once it starts (the service's time budgets: quick 15 minutes, thorough 180)
USUAL = {"fit": "seconds", "lossless": "under a minute", "quick": "about 15 minutes", "thorough": "up to about 3 hours"}


def is_final(j):
    """The run has ended. A thorough run stopped after its first result is not ended until the service has recorded the stop:
    it then ends "done", with that result (the service's runner.promote_quick_floor)."""
    st = j.get("status")
    if st == "stopped" and j.get("first_result") and not j.get("finished"):
        return False
    return st in FINAL


def kb(b):
    return "–" if b is None else f"{b / 1024:.1f} KB"


def pct(x):
    return "–" if x is None else f"{x * 100:.2f}%"


def change(a, b):
    if a in (None, 0) or b is None:
        return ""
    p = (b / a - 1) * 100
    return "0%" if abs(p) < 0.5 else f"{p:+.0f}%"


def ordinal(n):
    n = int(n)
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def when(ts):
    if not ts:
        return "–"
    return time.strftime("%Y-%m-%d %H:%M %Z", time.localtime(ts))


def short_when(ts):
    return time.strftime("%m-%d %H:%M", time.localtime(ts)) if ts else "–"


def duration(s):
    if s is None:
        return "–"
    s = int(round(s))
    if s < 60:
        return f"{s} s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m} min {s} s" if s else f"{m} min"
    h, m = divmod(m, 60)
    return f"{h} h {m} min"


def clip(t, n=MAX_LINE):
    t = " ".join(str(t or "").split())
    return t if len(t) <= n else t[: n - 1].rstrip() + "…"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def failed_verdict(j):
    return j.get("status") == "done" and str(j.get("verdict") or "").startswith("FAILED")


def outcome(j):
    """pass | no_model (refused / rejected within the limits) | failed | other"""
    v = str((j.get("summary") or {}).get("verdict") or j.get("verdict") or "")
    if j.get("status") != "done":
        return "other"
    if v.startswith("PASS") or v == "runs as is" or (j.get("kind") == "fit" and not v.startswith("FAILED")):
        return "pass"
    if v.startswith(("REFUSED", "REJECTED")):
        return "no_model"
    if v.startswith("FAILED"):
        return "failed"
    return "other"


def headline(j):
    p = j.get("params") or {}
    model = j.get("model") or j.get("model_name") or "model"
    bits = [f"{KIND.get(j.get('kind'), j.get('kind'))}{' (' + j['mode'] + ')' if j.get('mode') else ''} of {model}"]
    if p.get("target"):
        bits.append(f"on {p['target']}")
    return f"Run {j.get('id')}: " + " ".join(bits)


def status_line(j):
    st = j.get("status")
    if st == "queued":
        pos = j.get("position")
        return f"Status: queued{', ' + ordinal(pos) + ' in line' if pos else ''} (submitted {duration(time.time() - (j.get('created') or time.time()))} ago)."
    if st == "uploading":
        return "Status: the upload is being stored."
    if st == "running":
        # elapsed time against the usual length only: the service's own progress lines are its working notes
        el = time.time() - (j.get("started") or time.time())
        usual = USUAL.get(j.get("kind")) or USUAL["thorough" if j.get("mode") == "thorough" else "quick"]
        what = "thorough optimize" if j.get("kind") == "optimize" and j.get("mode") == "thorough" else KIND.get(j.get("kind"), "this run").lower()
        return (f"Status: running for {duration(el)} ({what} runs usually take {usual})." + first_line(j))
    if st == "done":
        return f"Status: {'failed' if failed_verdict(j) else 'done'} in {duration((j.get('usage') or {}).get('wall_seconds'))}."
    if st == "failed":
        return f"Status: failed. {clip(j.get('error') or 'The run failed.')}"
    if st == "refused":
        return f"Status: not accepted. {clip(j.get('error') or 'The upload was refused.')}"
    if st == "unsupported":
        return f"Status: not supported. {clip(j.get('error') or 'This model is not supported by this run yet.')}"
    if st == "stopped":
        if not is_final(j):
            return "Status: stopping; the first result is kept and is being recorded." + first_line(j)
        return "Status: stopped."
    return f"Status: {st}."


def first_line(j):
    """A thorough run's first result (the quick search it does first) while its own search goes on, else ""."""
    f = j.get("first_result")
    if not isinstance(f, dict) or not f.get("verdict"):
        return ""
    npu = f.get("memory_basis") == "vela"
    # SRAM only as measured (the service leaves an estimated side out since 0.1.1's review, 12-06; one it says is unmeasured is not shown)
    ram_ok = f.get("ram_after") is not None and f.get("ram_measured") is not False
    mem = ", ".join(x for x in [
        f"{'NPU SRAM' if npu else 'SRAM'} " + (f"{kb(f.get('ram_before'))} -> " if f.get("ram_before") is not None else "")
        + kb(f.get("ram_after")) if ram_ok else "",
        f"{'model array' if npu else 'flash'} {kb(f.get('flash_before'))} -> {kb(f.get('flash_after'))}" if f.get("flash_after") is not None else ""] if x)
    tail = (" The thorough search goes on and the better of the two ships; stop_run now keeps this one."
            if j.get("status") == "running" else "")
    return f" First result (the quick search a thorough run does first): {clip(f['verdict'], 120)}{'; ' + mem if mem else ''}.{tail}"


def _budget(t, key):
    v = (t or {}).get(key)
    return f" / {v:g} KB" if isinstance(v, (int, float)) else ""


def fit_rows(j, targets=None):
    tmap = {t["name"]: t for t in (targets or [])}
    rows = []
    for r in (j.get("summary") or {}).get("rows") or []:
        t = tmap.get(r.get("target"))
        rows.append([r.get("target"), clip(r.get("verdict"), 120), kb(r.get("arena_bytes")) + _budget(t, "ram_kb"),
                     kb(r.get("file_bytes")) + _budget(t, "flash_kb"), kb(r.get("lossless"))])
    return rows


FIT_HEAD = ["Chip", "Verdict", "SRAM / budget", "Flash / budget", "SRAM after lossless"]
# what an SRAM figure is, from the build the service measured it on (summary ram_build / ram_core, as the page says it). 0.1.1: every
# figure read "a 64-bit build: a 32-bit chip needs somewhat less", Cortex-M33 measurements on the default chip included
SRAM_NOTE_64 = "SRAM is the tensor arena, measured by running the model under TensorFlow Lite Micro (a 64-bit build: a 32-bit chip needs somewhat less)."
SRAM_NOTE_RV = "SRAM measured on TensorFlow Lite Micro built for a 32-bit RISC-V core (RV32IMAFD, run under QEMU)."
SRAM_NOTE_CORE = "SRAM is the tensor arena, measured on TensorFlow Lite Micro built for a {core} core (CMSIS-NN kernels, run under QEMU)."
SRAM_NOTE_C = ("SRAM and flash after are the C++ with no interpreter's, measured on its build for a {core} core, run under QEMU. The "
               ".tflite in the download needs more SRAM under TensorFlow Lite Micro: get_report says how much.")
# (12-06 review: a memory figure a customer reads is measured, never an estimate, even labelled: an unmeasured arena is not shown)
SRAM_NOTE_EST = ("SRAM is shown only where TensorFlow Lite Micro measured it: it did not run every file, so a tensor arena was not "
                 "measured (the notes or get_report say why).")
SRAM_NOTE_VELA = ("SRAM and flash are the NPU's as Arm Vela {vela}plans them{acc}: its SRAM arena and the compiled model array, not measured "
                  "on a board.")


def measured_ram(s, side):
    """A summary's SRAM figure for one side ("before" / "after") when it was measured (a TensorFlow Lite Micro run's arena, Vela's compile), else
    None: a service that predates the side flags (ram_before_measured / ram_after_measured) and says ram_measured False has both left out."""
    v = (s.get(side) or {}).get("ram")
    if s.get("memory_basis") == "vela" or s.get("ram_measured") is not False:
        return v
    return v if s.get(f"ram_{side}_measured") is True else None


def sram_note(s):
    """The sentence saying what the SRAM figures of a summary (or a Check fit row) are."""
    b, core = str(s.get("ram_build") or ""), s.get("ram_core")
    if s.get("memory_basis") == "vela":
        n = s.get("npu") or {}
        acc = (f" for {n['accelerator']}" + (f" ({n['system_config']}, memory mode {n.get('memory_mode')})" if n.get("system_config") else "")
               if n.get("accelerator") else "")
        return SRAM_NOTE_VELA.format(vela=f"{n['vela']} " if n.get("vela") else "", acc=acc)
    if s.get("ram_measured") is False:
        return SRAM_NOTE_EST
    if b == "rv32_c":
        return SRAM_NOTE_C.format(core="32-bit RISC-V")
    if b.startswith("rv32"):
        return SRAM_NOTE_RV
    if core and b.endswith("_c"):
        return SRAM_NOTE_C.format(core=core)
    if core:
        return SRAM_NOTE_CORE.format(core=core)
    return SRAM_NOTE_64


def fit_notes(rows):
    """Check fit's SRAM notes: one per kind of build, naming the chips when the rows differ."""
    by = {}
    for r in rows:
        by.setdefault(sram_note(r), []).append(str(r.get("target") or ""))
    if len(by) == 1:
        return list(by)
    return [f"{', '.join(t for t in ts if t)}: {n}" for n, ts in by.items()]


def result(j, targets=None, max_notes=3):
    """The figures of a finished run."""
    s = j.get("summary") or {}
    out = []
    v = str(s.get("verdict") or j.get("verdict") or "")
    if j.get("kind") == "fit":
        out.append(f"Verdict: {v or 'no result'}")
        rows = fit_rows(j, targets)
        if rows:
            out.append(table(FIT_HEAD, rows))
            out += fit_notes(s.get("rows") or [])
    else:
        out.append(f"Verdict: {v or 'no result'}")
        b, a = s.get("before") or {}, s.get("after") or {}
        vals = [b.get("ram"), a.get("ram"), b.get("flash"), a.get("flash"), b.get("accuracy"), a.get("accuracy")]
        if any(x is not None for x in vals):
            label = "Your file" if b.get("label") in (None, "your file") else "Before"
            vela = s.get("memory_basis") == "vela"
            ram_l = "NPU SRAM (Vela's arena)" if vela else "SRAM (tensor arena)"
            flash_l = ("Flash (Vela's model array)" if vela else
                       "Flash (firmware: code + model)" if s.get("flash_basis") == "firmware" else "Flash (model file)")
            rb, ra = measured_ram(s, "before"), measured_ram(s, "after")
            est = s.get("ram_measured") is False and not vela
            nm = lambda v: "not measured" if v is None and est else kb(v)
            rows = [[ram_l, nm(rb), nm(ra), change(rb, ra)],
                    [flash_l, kb(b.get("flash")), kb(a.get("flash")), change(b.get("flash"), a.get("flash"))]]
            if j.get("kind") == "optimize":
                name = {"dense": "Output fidelity", "multilabel": "Multi-label macro F1"}.get(s.get("task"), "Accuracy")
                where = ", ".join(x for x in [s.get("accuracy_runtime"),
                                              f"{int(s['accuracy_samples']):,} test samples" if s.get("accuracy_samples") else ""] if x)
                d = ""
                if b.get("accuracy") is not None and a.get("accuracy") is not None:
                    d = f"{(a['accuracy'] - b['accuracy']) * 100:+.2f} pts"
                rows.append([name + (f" ({where})" if where else ""), pct(b.get("accuracy")), pct(a.get("accuracy")), d])
            out.append(table(["", label, "After", "Change"], rows))
            out.append(sram_note(s))
    changes = [clip(c) for c in s.get("changes") or []]
    if changes:
        out.append("What changed:\n" + "\n".join(f"- {c}" for c in changes[:6]))
    if s.get("refusal") and (s["refusal"] or {}).get("advice"):
        out.append(clip(s["refusal"]["advice"], 600))
    advice = [clip(c) for c in s.get("advice") or []]
    if advice:
        out.append("What to do next (from the service):\n" + "\n".join(f"- {c}" for c in advice[:6]))
    warns = [clip(w, 300) for w in s.get("warnings") or []]
    if warns:
        more = f"\n- ... and {len(warns) - max_notes} more in the report (get_report)" if len(warns) > max_notes else ""
        out.append("Notes:\n" + "\n".join(f"- {w}" for w in warns[:max_notes]) + more)
    return "\n".join(out)


def next_step(j, downloaded=False):
    """One line saying what to do next."""
    k, st, o = j.get("kind"), j.get("status"), outcome(j)
    rid = j.get("id")
    if not is_final(j):
        return f"Next: wait_for_run(\"{rid}\") until it finishes."
    if st in ("failed", "unsupported", "refused") or o == "failed":
        return "Next: read the reason above, fix the input, and submit again; get_report(\"%s\") may say more." % rid
    if st == "stopped":
        return "Next: submit the run again when you are ready."
    if k == "fit":
        return ("Next: lossless(model, chip) gives less SRAM/flash with outputs identical to yours (no data); "
                "optimize(model, data, chip) goes further within an accuracy limit.")
    if o == "no_model":
        # (never the setting the run already used: a thorough run is not told to try effort='thorough', 12-06 second review)
        thorough = j.get("mode") == "thorough" or (j.get("params") or {}).get("effort") == "thorough"
        return ("Next: no model met every limit. Loosen one (accuracy_limit, ram_kb / flash_kb"
                + (")" if thorough else ", or effort='thorough')") + " and "
                f"run optimize again; get_report(\"{rid}\") has the details.")
    if o == "pass":
        if downloaded:
            return "Next: build the .tflite (or the c/ sources, see c/INTEGRATION.md) into the firmware."
        if j.get("has_download") and j.get("may_download") is False:
            return (f"Next: downloading the model is part of the paid plans; the full report is free: get_report(\"{rid}\").")
        if j.get("has_download"):
            return f"Next: download(\"{rid}\") unpacks the model and its C sources next to your model."
    return f"Next: get_report(\"{rid}\") for the details."


def job_text(j, targets=None, downloaded=False):
    out = [headline(j), status_line(j)]
    if j.get("status") == "done":
        out.append(result(j, targets))
    out.append(next_step(j, downloaded))
    return "\n".join(x for x in out if x)
