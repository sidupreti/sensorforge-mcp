"""0.1.1 (unreleased): what the tools say matches what the service does. Run lengths, first results, which build an SRAM figure was measured
on (and which figures are estimates), the zips and sizes the service takes, and the settings a float model's images need."""
import os
import re
import struct
import time
import zipfile

import pytest

from sensorforge_mcp import datacheck, files, fmt
from sensorforge_mcp.api import ServiceError
from sensorforge_mcp.modelinfo import read_model

HERE = os.path.dirname(__file__)
INT8 = os.path.join(HERE, "data", "tiny_int8.tflite")
FLOAT = os.path.join(HERE, "data", "tiny_float.tflite")
ONNX = os.path.join(HERE, "data", "tiny.onnx")


def _job(**kw):
    j = dict(id="abc", kind="optimize", mode="quick", status="done", model="m.tflite", params=dict(target="nrf54l15"),
             usage=dict(wall_seconds=60.0), summary={})
    j.update(kw)
    return j


# ---------------------------------------------------------------- run lengths and first results (R030)

def test_a_thorough_run_at_90_minutes_is_not_said_to_take_up_to_an_hour():
    j = _job(status="running", mode="thorough", started=time.time() - 90 * 60)
    t = fmt.status_line(j)
    assert "up to an hour" not in t and "up to about 3 hours" in t and "1 h 30 min" in t, t
    assert "about 15 minutes" in fmt.status_line(_job(status="running", mode="quick", started=time.time() - 60))


def test_first_result_is_shown_and_a_stop_after_it_is_not_final_until_recorded():
    f = dict(verdict="PASS", ram_before=24640, ram_after=14500, flash_before=47616, flash_after=14200)
    run = _job(status="running", mode="thorough", started=time.time() - 1200, first_result=f)
    t = fmt.status_line(run)
    assert "First result (the quick search a thorough run does first): PASS; SRAM 24.1 KB -> 14.2 KB" in t, t
    assert "stop_run now keeps this one" in t
    stopping = dict(run, status="stopped", finished=None)
    assert not fmt.is_final(stopping) and "being recorded" in fmt.status_line(stopping)
    assert fmt.next_step(stopping).startswith("Next: wait_for_run")
    assert fmt.is_final(dict(stopping, finished=time.time())) and fmt.is_final(dict(stopping, first_result=None))


# ---------------------------------------------------------------- what an SRAM figure is (R039, R135)

def _summary(**kw):
    s = dict(verdict="PASS", before=dict(ram=24640, flash=47616, accuracy=0.93, label="your file"),
             after=dict(ram=14500, flash=14200, accuracy=0.928), ram_measured=True, task="classification")
    s.update(kw)
    return s


def test_cortex_m_measurements_are_not_called_a_64_bit_build():
    t = fmt.result(_job(summary=_summary(ram_build="cm33", ram_core="Cortex-M33")))
    assert "64-bit" not in t and "built for a Cortex-M33 core" in t, t
    rows = [dict(target="nrf54l15", verdict="runs as is", arena_bytes=1, file_bytes=1, ram_build="cm33", ram_core="Cortex-M33"),
            dict(target="riscv-512k", verdict="runs as is", arena_bytes=1, file_bytes=1, ram_build="rv32")]
    t = fmt.result(_job(kind="fit", summary=dict(verdict="runs as is", rows=rows)))
    assert "64-bit" not in t and "nrf54l15: SRAM is the tensor arena, measured on TensorFlow Lite Micro built for a Cortex-M33" in t
    assert "riscv-512k: SRAM measured on TensorFlow Lite Micro built for a 32-bit RISC-V core" in t
    assert "a 64-bit build" in fmt.result(_job(summary=_summary(ram_build=None)))      # a figure the service gives no build for


def test_an_unmeasured_sram_figure_is_not_shown_and_an_npu_figure_is_velas_plan():
    """12-06 review: a memory figure a customer reads is measured, never an estimate, even labelled ("SRAM (tensor arena, estimate)" with
    the estimate's figures)."""
    t = fmt.result(_job(summary=_summary(ram_measured=False, ram_build="cm33", ram_core="Cortex-M33")))
    row = next(l for l in t.splitlines() if "SRAM (tensor arena)" in l)
    assert "estimate" not in row and row.count("not measured") == 2 and "24.1" not in row and "14.2" not in row, t
    assert "shown only where TensorFlow Lite Micro measured it" in t and "measured on TensorFlow" not in t, t
    # the service's side flags: the measured side shown, the other not (an older service's summary has none: both left out above)
    t = fmt.result(_job(summary=_summary(ram_measured=False, ram_before_measured=True, ram_after_measured=False)))
    row = next(l for l in t.splitlines() if "SRAM (tensor arena)" in l)
    assert "24.1 KB" in row and "not measured" in row and "14.2" not in row, row
    # a thorough run's first result: SRAM only when it was measured
    f = dict(verdict="PASS", ram_before=24640, ram_after=14500, flash_before=47616, flash_after=14200)
    assert "SRAM" not in fmt.first_line(dict(status="running", first_result=dict(f, ram_measured=False)))
    assert "SRAM 14.2 KB" in fmt.first_line(dict(status="running", first_result=dict(f, ram_before=None)))
    npu = dict(accelerator="ethos-u55-256", system_config="RA8P1", memory_mode="Sram_Only", vela="5.2.0")
    t = fmt.result(_job(summary=_summary(memory_basis="vela", npu=npu)))
    assert "NPU SRAM (Vela's arena)" in t and "Flash (Vela's model array)" in t and "not measured on a board" in t, t
    assert "Arm Vela 5.2.0 plans them for ethos-u55-256 (RA8P1, memory mode Sram_Only)" in t


# ---------------------------------------------------------------- the zips and sizes the service takes (R051, R061)

def test_an_onnx_with_its_weights_file_and_a_renamed_c_array_are_taken(tmp_path):
    z = tmp_path / "export.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.write(ONNX, "export/model.onnx")
        f.writestr("export/model.onnx.data", b"\0" * 64)
    assert files.check_model(str(z)) == str(z)
    with zipfile.ZipFile(z, "w") as f:
        f.write(ONNX, "a.onnx")
        f.write(ONNX, "b.onnx")
    with pytest.raises(ServiceError, match="several .onnx models"):
        files.check_model(str(z))
    data = open(INT8, "rb").read()
    pad = data + b"\0" * (-len(data) % 4)
    words = struct.unpack(f"<{len(pad) // 4}I", pad)
    fw = tmp_path / "fw.zip"
    with zipfile.ZipFile(fw, "w") as f:
        f.writestr("person_detection/person_detect_model_data.cc", "#define ALIGN 0x10\nalignas(16) const uint32_t g_model[] = {"
                   + ", ".join(f"0x{w:08x}" for w in words) + "};\n")
        f.writestr("person_detection/main.cc", "int main() { return 0; }\n")
    assert files.check_model(str(fw)) == str(fw)
    assert read_model(str(fw)).inputs[0].shape == [None, 49, 10, 1]


_PATHOLOGICAL = {
    "nested braces": "x[] = " + "{" * 30000 + "}" * 30000,
    "an array per brace": "x[]={" * 12000,
    "unclosed comments in arrays": "x[]={/*/*" * 6000,
    "a 2D array": "const unsigned char m[1][20000] = {{" + ", ".join("0x%02x" % (b % 256) for b in range(20000)) + "}};",
    "std::array": "std::array<uint8_t, 20000> m = {{" + ", ".join(str(b % 256) for b in range(20000)) + "}};",
    "a model as a string literal": 'const char m[] = "' + "\\x1c" * 60000 + '";',
    "a #define byte list": "#define BYTES " + ", ".join("0x%02x" % (b % 256) for b in range(20000)) + "\nconst unsigned char m[] = { BYTES };",
    "unclosed comments": "/*" * 30000 + " x[] = {1};",
    "a 100,000-digit number": "x[] = {" + "1" * 100000 + "};",
    "no ends": "const unsigned char m[] = {" + "0x1c, 0x00, 0x00, 0x00, 0x54, 0x46, 0x4c, 0x33, " * 4000,
}


def test_c_array_reading_is_linear_on_pathological_sources(tmp_path):
    """12-06 review P1: one regex over the whole file took 4.3 s on 30 KB of nested braces and 18 s on 60 KB. Each of these is passed
    over in well under a second, by the check before an upload and by read_model."""
    from sensorforge_mcp import carray
    for what, src in _PATHOLOGICAL.items():
        t0 = time.time()
        # ("no ends" starts like a model but never ends: neither the check nor the reader takes it, as the service)
        assert not carray.has_tflite(src) and carray.tflite_in(src) is None, what
        assert time.time() - t0 < 2.0, (what, time.time() - t0)
    z = tmp_path / "fw.zip"
    with zipfile.ZipFile(z, "w") as f:
        for i, (what, src) in enumerate(_PATHOLOGICAL.items()):
            f.writestr(f"fw/lib/t{i}.c", src)
    t0 = time.time()
    with pytest.raises(ServiceError, match="holds no model|too many or too large"):
        files.check_model(str(z))
    assert time.time() - t0 < 5.0
    # a 2D array, a std::array and an array with offset comments are read
    data = open(INT8, "rb").read()
    hexes = ", ".join(f"0x{b:02x}" for b in data)
    for src in (f"const unsigned char m[1][{len(data)}] = {{{{{hexes}}}}};",
                f"static const std::array<uint8_t, {len(data)}> m = {{{{{hexes}}}}};",
                "const unsigned char m[] = {\n" + "\n".join(f"  /* 0x{i:04x} */ 0x{b:02x}," for i, b in enumerate(data)) + "\n};"):
        assert carray.tflite_in(src) == data


def test_next_step_after_a_thorough_run_does_not_suggest_thorough():
    rej = dict(verdict="REJECTED: accuracy")
    q = fmt.next_step(_job(summary=rej, verdict="REJECTED: accuracy"))
    t = fmt.next_step(_job(summary=rej, verdict="REJECTED: accuracy", mode="thorough"))
    assert "effort='thorough'" in q and "effort='thorough'" not in t and "accuracy_limit, ram_kb / flash_kb)" in t, (q, t)


def test_c_array_check_is_fast_on_purpose_made_zips_and_reads_the_model_after_them(tmp_path):
    """12-06 second review: a 0.57 MB zip of a 205 MB source with an array every 1 KB took 34 s here, and once the budget ran out a valid
    model in a later file was called missing. Within the service's limits now; a file over its own limit is left for the next one,
    build/ and hidden folders are not read, and a zip over the limits is said so before any upload."""
    from sensorforge_mcp import carray
    data = open(INT8, "rb").read()
    model = "const unsigned char g_net[] = {" + ", ".join(f"0x{b:02x}" for b in data) + "};\n"
    z = tmp_path / "fw.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        f.writestr("fw/src/tables.c", ("x[] = {" + "a" * 1017 + "\n") * 20000)
        f.writestr("fw/src/z_net.cc", model)
        f.writestr("fw/build/model_old.cc", "const unsigned char g[] = {0x1c,0,0,0,0x54,0x46,0x4c,0x33,1,2};\n")
        f.writestr("fw/.git/model_x.c", "const unsigned char g[] = {0x1c,0,0,0,0x54,0x46,0x4c,0x33,1,2};\n")
    with zipfile.ZipFile(z) as zz:
        names = zz.namelist()
        assert carray.sources_in_zip(names, zz) == ["fw/src/tables.c", "fw/src/z_net.cc"]
        t0 = time.process_time()
        assert carray.zip_has_tflite(zz, names) == "fw/src/z_net.cc"
        assert time.process_time() - t0 < 1.0
    assert files.check_model(str(z)) == str(z) and read_model(str(z)).inputs[0].shape == [None, 49, 10, 1]
    big = tmp_path / "many.zip"
    with zipfile.ZipFile(big, "w", zipfile.ZIP_DEFLATED) as f:
        for i in range(10):
            f.writestr(f"fw/lib/t{i}.c", (("int long " * 50)[:500] + "x[] = {1, 2};\n") * 3000)
    t0 = time.process_time()
    with pytest.raises(ServiceError, match="too many or too large for the service to find the model's array in"):
        files.check_model(str(big))
    assert time.process_time() - t0 < 1.0


def test_zip_order_top_folder_and_several_models_as_the_service(tmp_path):
    """12-06 third review: a vendored example model (lib/tflm/examples/magic_wand/...) was taken before the project's own src/model.cpp;
    a zip whose one top folder is build/ was refused here though the service searches from that folder; two different models at the same
    level are refused, as the service's run refuses them."""
    from sensorforge_mcp import carray
    from sensorforge_mcp.modelinfo import ModelReadError
    data = open(INT8, "rb").read()
    arr = lambda name, b: f"const unsigned char {name}[] = {{" + ", ".join(f"0x{x:02x}" for x in b) + "};\n"
    other = b"\x1c\x00\x00\x00TFL3" + bytes(range(255, -1, -1)) * 4
    z = tmp_path / "proj.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("proj/lib/tflm/examples/magic_wand/magic_wand_model_data.cpp", arr("g_mw", other))
        f.writestr("proj/src/model.cpp", arr("g_model", data))
    with zipfile.ZipFile(z) as zz:
        assert carray.zip_has_tflite(zz, zz.namelist()) == "proj/src/model.cpp"
    assert read_model(str(z)).inputs[0].shape == [None, 49, 10, 1]
    b = tmp_path / "build.zip"
    with zipfile.ZipFile(b, "w") as f:
        f.writestr("build/src/model_data.cc", arr("g_model", data))
    assert files.check_model(str(b)) == str(b) and read_model(str(b)).inputs[0].shape == [None, 49, 10, 1]
    two = tmp_path / "two.zip"
    with zipfile.ZipFile(two, "w") as f:
        f.writestr("proj/src/model_a.cc", arr("g_a", data))
        f.writestr("proj/src/model_b.cc", arr("g_b", other))
    with pytest.raises(ModelReadError, match="several different models at the same level"):
        read_model(str(two))


def test_c_array_check_reads_a_header_and_the_reader_holds_about_the_model(tmp_path, monkeypatch):
    """The list of every value cost ~250 bytes per model byte, and read_model had no size cap. The check before an upload reads a
    few values of each array; read_model holds about the model's own bytes, and stops at its cap with a clear error."""
    import tracemalloc
    from sensorforge_mcp import carray, modelinfo
    head = open(INT8, "rb").read()
    data = head + bytes((i * 7919) & 0xFF for i in range(12 * 1024 * 1024 - len(head)))     # 12 MB: read from a temporary file
    cc = "const unsigned char g_model_data[] = {\n" + ",\n".join(
        ", ".join(f"0x{b:02x}" for b in data[i:i + 12]) for i in range(0, len(data), 12)) + "\n};\n"
    fw = tmp_path / "fw.zip"
    with zipfile.ZipFile(fw, "w", zipfile.ZIP_DEFLATED) as f:
        f.writestr("fw/src/model_data.cc", cc)
        f.writestr("fw/src/other.cc", "x[]={" * 1000)
    del cc
    with zipfile.ZipFile(fw) as z:
        names = z.namelist()
        tracemalloc.start()
        t0 = time.time()
        assert carray.zip_has_tflite(z, names) == "fw/src/model_data.cc"
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        assert time.time() - t0 < 10 and peak < 8 * 1024 * 1024, peak         # (the member is copied out in 1 MB pieces)
        n, got = carray.zip_tflite(z, names)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    assert n == "fw/src/model_data.cc" and got == data and peak < 4 * len(data), peak
    monkeypatch.setattr(carray, "MAX_MODEL_BYTES", 1024 * 1024)
    with pytest.raises(modelinfo.ModelReadError, match="model_data.cc: its C array holds more than 1 MB"):
        read_model(str(fw))


def test_model_size_limit_is_the_services(tmp_path):
    big = tmp_path / "big.tflite"
    with open(big, "wb") as f:
        f.write(b"\x1c\x00\x00\x00TFL3")
        f.truncate(60 * 1024 * 1024)            # sparse
    assert files.check_model(str(big)) == str(big)          # 0.1.0 refused anything over 50 MB; the service takes 100
    with pytest.raises(ServiceError, match="up to 40 MB"):
        files.check_model(str(big), 40 * 1024 * 1024)


# ---------------------------------------------------------------- a float model's images need their scaling (R040, R078)

def _images(tmp_path, names):
    z = tmp_path / "d.zip"
    with zipfile.ZipFile(z, "w") as f:
        for n in names:
            f.writestr(n, b"\xff\xd8\xff")
    return str(z)


def test_float_model_with_images_needs_image_scaling(tmp_path):
    imgs = _images(tmp_path, [f"{c}/{i}.jpg" for c in "abcd" for i in range(3)])
    for m in (ONNX, FLOAT):
        need = datacheck.scaling_needed(m, imgs)
        assert need and "image_scaling ('0..1', '-1..1' or 'imagenet')" in need, m
    assert datacheck.scaling_needed(INT8, imgs) is None
    assert any("image_scaling" in n for n in datacheck.check(FLOAT, imgs).notes)


def test_a_zip_of_wav_folders_is_told_to_come_as_an_npz(tmp_path):
    z = _images(tmp_path, [f"{c}/{i}.wav" for c in ("yes", "no") for i in range(3)])
    r = datacheck.check(INT8, z)
    assert not r.ok and "6 audio files" in r.problems[0] and ".npz" in r.problems[0], r.problems
