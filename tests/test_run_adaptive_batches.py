import json, os, subprocess, sys
import pytest

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "prepare_proteins", "scripts", "runAdaptiveBatches.py")
ATOM = "ATOM      1  N   %s A   1      %6.3f   0.000   0.000  1.00  0.00           N\n"
STUB = '''
import json, os
def main(path):
    c = json.load(open(path)); o = c["generalParams"]["outputPath"]; os.makedirs(o + "/0")
    open("calls", "a").write(json.dumps([path, c]) + "\\n")
    for i in range(len(c["generalParams"]["initialStructures"]) - int(os.environ.get("MISSING", 0))):
        open(o + "/0/report_%d" % (i + 1), "w").close()
'''


@pytest.fixture
def run(tmp_path):
    (tmp_path / "stub" / "AdaptivePELE").mkdir(parents=True)
    (tmp_path / "stub" / "AdaptivePELE" / "__init__.py").write_text("")
    (tmp_path / "stub" / "AdaptivePELE" / "adaptiveSampling.py").write_text(STUB)
    (tmp_path / "ref.pdb").write_text(ATOM % ("VAL", 0))
    for b, n in (("a", 2), ("b", 1)):
        (tmp_path / b).mkdir()
        for i in range(n):
            (tmp_path / b / ("%d.pdb" % i)).write_text(ATOM % ("VAL", i + 1))
    (tmp_path / "adaptive.conf").write_text(json.dumps({
        "generalParams": {"restart": True, "outputPath": "output", "initialStructures": [str(tmp_path / "ref.pdb")]},
        "simulation": {"params": {"iterations": 1, "processors": 12, "seed": 7}}}))

    def _run(*args, **env):
        return subprocess.run([sys.executable, os.path.abspath(SCRIPT), *args], cwd=tmp_path, capture_output=True, text=True,
                              env=dict(os.environ, PYTHONPATH=str(tmp_path / "stub"), **env))
    _run.path = tmp_path
    return _run


def calls(run):
    f = run.path / "calls"
    return [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []


def test_each_batch_gets_its_structures_and_output(run):
    before = (run.path / "adaptive.conf").read_text()
    r = run("a", "b/", "--processors", "3")
    assert r.returncode == 0, r.stderr
    (_, a), (_, b) = calls(run)
    assert [os.path.basename(s) for s in a["generalParams"]["initialStructures"]] == ["0.pdb", "1.pdb"]
    assert (a["generalParams"]["outputPath"], b["generalParams"]["outputPath"]) == ("output_a", "output_b")
    assert (a["simulation"]["params"]["processors"], b["simulation"]["params"]["processors"]) == (3, 2)
    assert a["generalParams"]["restart"] is False and a["simulation"]["params"]["seed"] == 7
    assert (run.path / "adaptive.conf").read_text() == before


@pytest.mark.parametrize("problem", ["atoms", "processors", "exists", "empty", "repeated"])
def test_problems_stop_before_any_batch_runs(run, problem):
    args, procs = ["a", "b"], "3"
    if problem == "atoms":
        (run.path / "b" / "0.pdb").write_text(ATOM % ("ALA", 1))
    elif problem == "processors":
        procs = "2"
    elif problem == "exists":
        (run.path / "output_b").mkdir()
    elif problem == "empty":
        (run.path / "b" / "0.pdb").unlink()
    else:
        args = ["a", "a"]
    assert run(*args, "--processors", procs).returncode != 0
    assert calls(run) == []


def test_missing_reports_stop_the_run(run):
    assert run("a", "b", "--processors", "3", MISSING="1").returncode != 0
    assert len(calls(run)) == 1
