"""CLI progress stays separate from the results consumed by scripts."""

import json
import sys
from types import SimpleNamespace

from pyscf_esd._output import Progress, configure_pyscf_logging, using_progress
from pyscf_esd.cli import main


def test_antenna_progress_levels_do_not_change_reports(tmp_path, capsys):
    source = tmp_path / "model.json"
    source.write_text(json.dumps({
        "schema_version": 1,
        "states": ["ligand", "metal"],
        "initial": {"ligand": 1},
        "times_s": [0, 1],
        "transfers": [{"donor": "ligand", "acceptor": "metal", "coupling_ev": 1e-8,
                       "fcwd_ev_inverse": 1.0}],
    }), encoding="utf-8")
    reports = []
    for level in (0, 1, 2, 3):
        output = tmp_path / f"output-{level}"
        assert main(["antenna", str(source), "--no-plots", "--output", str(output),
                     "--verbosity", str(level)]) == 0
        stdout, stderr = capsys.readouterr()
        assert stdout.strip() == str(output / "antenna.json")
        if level == 0:
            assert not stderr
        else:
            assert "Propagating populations" in stderr and "total wall time" in stderr
            assert ("Evaluating transfer channel 1/1" in stderr) == (level >= 2)
        reports.append((output / "report.txt").read_text(encoding="utf-8"))
    assert len(set(reports)) == 1


def test_native_pyscf_logs_are_opt_in_and_use_stderr():
    original_stream = object()
    for level in (0, 1, 2, 3):
        mol = SimpleNamespace(verbose=0, stdout=original_stream)
        with using_progress(Progress(level, "Test")):
            configure_pyscf_logging(mol)
            assert mol.verbose == (4 if level == 3 else 0)
            assert mol.stdout is (sys.stderr if level == 3 else original_stream)
    mol = SimpleNamespace(verbose=0, stdout=original_stream)
    configure_pyscf_logging(mol)
    assert mol.verbose == 0 and mol.stdout is original_stream
