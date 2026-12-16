"""Run the published recipes in a temporary workspace with the installed package."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
MT = "python -m synthts -model examples/mta.XMLSITE -mode MT -source noise -dur 1800 -seed 42 -out runs/mt"
AMT = "python -m synthts -model examples/mtb.XMLSITE -mode AMT -source lines -dur 120 -seed 42 -out runs/amt"
PAIR = "python -m synthts -model examples/mta.XMLSITE examples/mtb.XMLSITE -mode MT -source noise -dur 1800 -seed 42 -out runs/pair"
QC = "python -m synthts -qc runs/pair"


def run(command, folder):
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", *command.split()[1:]],
        cwd=folder, capture_output=True, encoding="utf-8", timeout=180
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    line = proc.stdout.rstrip().splitlines()[-1]
    assert line.startswith("SYNTHTS_SUMMARY ")
    return json.loads(line.split(" ", 1)[1])


def test_documented_commands():
    for filename in ("README.md", "README.zh-CN.md", "examples/README.md"):
        lines = (ROOT / filename).read_text(encoding="utf-8").splitlines()
        assert MT in lines and AMT in lines
        if filename.startswith("examples/"):
            assert PAIR in lines and QC in lines


@pytest.mark.parametrize("command,folder,sites", [
    (MT, "mt", ["MTA"]),
    (AMT, "amt", ["MTB"]),
    (PAIR, "pair", ["MTA", "MTB"]),
])
def test_example(command, folder, sites, tmp_path):
    models = tmp_path / "examples"
    models.mkdir()
    for name in ("mta.XMLSITE", "mtb.XMLSITE"):
        shutil.copyfile(ROOT / "examples" / name, models / name)
    result = run(command, tmp_path)
    is_amt = folder == "amt"
    bands = ["TS2", "TS3", "TS4"] if is_amt else ["TS3", "TS4", "TS5"]
    route = "legacy_anchor_frequency" if is_amt else "acquisition_sample_rate"
    assert result["mode"] == ("AMT" if is_amt else "MT")
    assert result["source"] == ("lines" if is_amt else "noise")
    assert result["calibration_routing"] == route
    assert sorted(result["schemas"]) == bands
    assert sorted(result["sites"]) == sites
    assert result["seed"] == 42
    out = tmp_path / "runs" / folder
    files = {f"{site}.{ext}" for site in sites for ext in [*bands, "TBL"]}
    files.update(f"{site}_dense.XMLSITE" for site in sites)
    assert result["n_files"] == len(files)
    assert {p.name for p in out.iterdir() if p.stat().st_size} == files
    if command == PAIR:
        qc = run(QC, tmp_path)
        assert qc["action"] == "qc" and qc["n_sites"] == 2
        data = json.loads((out / "qc_summary.json").read_text(encoding="utf-8"))
        assert sorted(data["sites"]) == sites
        for site in sites:
            metrics = data["sites"][site]["metrics"]
            assert metrics["XY"]["n_freq"] > 0 and metrics["YX"]["n_freq"] > 0
            assert (out / f"qc_{site}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
