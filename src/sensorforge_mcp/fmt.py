"""Compact text for the agent: the verdict line, the before -> after table, the next step. No raw JSON."""
from __future__ import annotations

import time

KIND = {"fit": "Check fit", "lossless": "Lossless", "optimize": "Optimize", "npu": "Optimize for NPU"}
FINAL = ("done", "failed", "stopped", "unsupported", "refused")
MAX_LINE = 400
# the longest an Optimize run may take once it starts, in minutes: the service's own limits (its /api/me "limits.minutes"; quick 30 and
# thorough 225 in the 12-22 release). Waiting in line comes on top.
LIMIT_MIN = {"quick": 30, "thorough": 225}


def span(minutes):
    """A limit in minutes in words, rounded up to 5 minutes, as the service's page says it: 225 -> "3 hours 45 minutes"."""
    n = -(-int(minutes) // 5) * 5
    h, m = divmod(n, 60)
    return " ".join(x for x in [f"{h} hour{'' if h == 1 else 's'}" if h else "", f"{m} minutes" if m else ""] if x)


def run_length(mode, minutes=None):
    """How long an Optimize run takes, in the page's words (quick: about 15 minutes for small models; thorough: several hours on many
    models), up to the service's limit: minutes when the service said it (/api/me), else LIMIT_MIN."""
    cap = minutes or LIMIT_MIN.get(mode)
    most = f", up to about {span(cap)}" if cap else ""
    return ("several hours on many models" if mode == "thorough" else "about 15 minutes for small models, longer for larger ones") + most


def limits_minutes(me):
    """The service's run-length limits from /api/me ({"quick": 30, "thorough": 225}), or {} when it does not say."""
    lim = (me or {}).get("limits") if isinstance((me or {}).get("limits"), dict) else {}
    mins = lim.get("minutes") if isinstance(lim.get("minutes"), dict) else {}
    return {k: v for k, v in mins.items() if isinstance(v, (int, float)) and v > 0}


# (service, Sid 12-23) the NPU compute reductions by name, the name first and the number after it: light / medium / high for at least
# 25 / 50 / 70% fewer multiply-accumulates. The tool takes either and sends the number (every service release takes it).
LEVELS = {"light": 25, "medium": 50, "high": 70}


def level_name(pct):
    """'medium' for 50, else None."""
    try:
        return next((k for k, v in LEVELS.items() if v == float(pct)), None)
    except (TypeError, ValueError):
        return None


def level_words(pct):
    """'Medium (at least 50% fewer multiply-accumulates)'; a number without a name: 'at least 37% fewer multiply-accumulates'; None: None."""
    try:
        pct = float(pct)
    except (TypeError, ValueError):
        return None
    n, w = level_name(pct), f"at least {pct:g}% fewer multiply-accumulates"
    return f"{n.capitalize()} ({w})" if n else w


# how long a run usually takes once it starts
USUAL = {"fit": "seconds", "lossless": "under a minute", "quick": run_length("quick"), "thorough": run_length("thorough")}
# an NPU accelerator run (the service's npu_hours: 8 h for Thorough, plus the machine's start): what the page says
NPU_HOURS = 8.0


def npu_length(hours=None):
    """How long an NPU accelerator run takes once its machine is free: its time budget plus the machine's start, as the page says it."""
    return f"up to about {span(round((hours or NPU_HOURS) * 60) + 10)}, on a machine of its own"


# the service's words for an NPU run's states (service/npujobs.py), as the page shows them
NPU_STATES = {"uploading": "uploading", "queued_remote": "waiting for a machine", "launching": "starting a machine",
              "remote": "running", "collecting": "finishing"}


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
    # an NPU run that ships a file: the cut reached, or less compute than asked (TARGET MISSED); the service (rc-dec23c) names them
    # cut_reached / target_missed, an older one PASS / TARGET MISSED. Never "fix the input and run again" for these (review c6 M1)
    if j.get("kind") == "npu" and (v in ("cut_reached", "target_missed") or v.startswith(("PASS", "TARGET MISSED", "Cut reached"))):
        return "pass"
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
    if j.get("kind") == "npu" and st in NPU_STATES:
        now = next((clip(l, 200) for l in reversed(j.get("log") or []) if l), "").rstrip(".")
        if now.lower() == NPU_STATES[st]:
            now = ""
        return f"Status: {NPU_STATES[st]}{' (' + now + ')' if now else ''}. NPU runs take {npu_length()}."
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


def macs(x):
    return "–" if x is None else f"{x / 1e9:.2f} G" if x >= 1e9 else f"{x / 1e6:.1f} M"


# (service, Sid 12-23) each measure's plain name, as the page's row says it ("Accuracy (COCO AP)"): the service's metric_label, else from its metric
METRIC_LABELS = (("agreement with the original", "agreement with your model"), ("top-1", "top-1"), ("mask AP", "mask AP"),
                 ("keypoint AP", "keypoint AP"), ("face AP", "face AP"), ("mIoU", "mIoU"), ("AP@", "COCO AP"))


def metric_label(s):
    m = str(s.get("metric") or "")
    return s.get("metric_label") or next((w for k, w in METRIC_LABELS if m.startswith(k)), m or None)


def npu_result(j, max_notes=4):
    """An NPU accelerator run's figures: compute and the model's measure, before and after (the page's table)."""
    s = j.get("summary") or {}
    # (service rc-dec23c, Sid 12-22 23:30) "Cut reached (N% fewer MACs)" / TARGET MISSED in words (verdict_text; verdict is cut_reached /
    # target_missed), the accuracy before -> after in the headline, and a plain warning past a 5-point drop
    v = str(s.get("verdict_text") or s.get("verdict") or j.get("verdict") or "")
    out = [f"Verdict: {v or 'no result'}"]
    asked = level_words((j.get("params") or {}).get("macs_cut") or s.get("macs_cut_asked"))
    if asked:                               # (Sid 12-23: the compute reduction asked, by name)
        out.append(f"Compute reduction: {asked}.")
    if s.get("headline"):
        out.append(clip(s["headline"], 300))
    if s.get("accuracy_warning") and s.get("accuracy_hint"):
        out.append("Warning: " + clip(s["accuracy_hint"], 300))
    b, a = s.get("before") or {}, s.get("after") or {}
    if any(x is not None for x in (b.get("macs"), a.get("macs"), b.get("accuracy"), a.get("accuracy"))):
        # (service, Sid 12-23) the row as the page says it: "Accuracy (COCO AP)", and under the table what was run on what, in the service's
        # words ("2,000 of your 5,000 test photos (a random sample)"); an older service: its sample count and split
        label = metric_label(s)
        on = s.get("accuracy_samples_words") or (f"{int(s['accuracy_samples']):,} test samples" + (f" ({s['test_split']})" if s.get("test_split") else "")
                                                 if s.get("accuracy_samples") else "")
        d = f"{(a['accuracy'] - b['accuracy']) * 100:+.2f} pts" if b.get("accuracy") is not None and a.get("accuracy") is not None else ""
        rows = [["Compute (multiply-accumulates per inference)", macs(b.get("macs")), macs(a.get("macs")), change(b.get("macs"), a.get("macs"))],
                ["Weights (parameters)", f"{b['params']:,}" if b.get("params") is not None else "–",
                 f"{a['params']:,}" if a.get("params") is not None else "–", change(b.get("params"), a.get("params"))],
                [f"Accuracy ({label})" if label else "Accuracy", pct(b.get("accuracy")), pct(a.get("accuracy")), d]]
        out.append(table(["", "Your model", "After", "Change"], rows))
        if on:
            out.append(f"Measured by running the ONNX file on {on}.")
        out.append("Compute is counted from the model's operators, not timed: measure the speed on your accelerator with its own tools.")
    # (the service sends the run's notes in "changes": what the download holds, the color order used, the machine; then any warnings)
    notes = [clip(x, 300) for x in (s.get("changes") or []) + (s.get("download_notes") or []) + (s.get("warnings") or [])]
    if notes:
        out.append("Notes:\n" + "\n".join(f"- {x}" for x in notes[:max_notes]))
    return "\n".join(out)


def result(j, targets=None, max_notes=3):
    """The figures of a finished run."""
    if j.get("kind") == "npu":
        return npu_result(j)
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
        if s.get("headline"):           # the closest result and what it misses, in words (a run that met no limit)
            out.append(clip(s["headline"], 300))
        goal_words = [clip(it.get("words"), 300) for it in ((s.get("goals") or {}).get("items") or [])
                      if isinstance(s.get("goals"), dict) and isinstance(it, dict) and it.get("words")]
        if goal_words:
            out.append("Your targets:\n" + "\n".join(f"- {w}" for w in goal_words))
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
    opts = options_table(j)
    if opts:
        out.append(opts)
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


def options_table(j):
    """The run's other options (files it also measured on your test data, each with what it misses), as a table, or ""."""
    s = j.get("summary") or {}
    opts = [o for o in s.get("options") or [] if isinstance(o, dict) and o.get("n") is not None]
    if not opts:
        return ""
    metric = {"output fidelity": "Output fidelity", "macro F1": "Macro F1"}.get(opts[0].get("metric"), "Accuracy")
    npu = opts[0].get("memory_basis") == "vela"
    rows = [[f"Option {o['n']}", kb(o.get("ram")), kb(o.get("flash")), "not measured" if o.get("accuracy") is None else pct(o.get("accuracy")),
             clip(o.get("miss"), 200) + (f" Inputs and outputs differ from your file's: {clip('; '.join(o['differences']), 150)}."
                                         if o.get("differences") else "")] for o in opts]
    can = j.get("may_download") is not False and any(o.get("has_download") for o in opts)
    tail = (f"\ndownload(\"{j.get('id')}\", option=N) unpacks one of them." if can else "")
    return ("Other options" + (f" ({clip(s['options_intro'], 200)})" if s.get("options_intro") else "") + ":\n"
            + table(["", "NPU SRAM" if npu else "SRAM", "Flash", metric, "What it misses"], rows) + tail)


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
    if k == "npu":
        if o == "pass" and downloaded:
            return "Next: compile optimized.onnx with your NPU's own compiler and measure its speed and accuracy there."
        if o == "pass" and j.get("has_download") and j.get("may_download") is not False:
            return f"Next: download(\"{rid}\") unpacks optimized.onnx, report.md and README.txt next to your model."
        if o == "pass" and j.get("has_download"):
            return f"Next: downloading the model is part of the paid plans; the full report is free: get_report(\"{rid}\")."
        return f"Next: get_report(\"{rid}\") says why; fix the input and call optimize_for_npu again."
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
