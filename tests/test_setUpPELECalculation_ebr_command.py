"""setUpPELECalculation(energy_by_residue=True) must build a valid EBR script command.

Regression: the command concatenated an undefined `new_version` (NameError) and glued
`--new_version` onto the energy type with no space."""
import argparse
import os

import prepare_proteins

PDB = """ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      5  CB  ALA A   1       1.988  -0.773  -1.199  1.00  0.00           C
HETATM    6  C1  LIG L   1       5.000   5.000   5.000  1.00  0.00           C
END
"""


def _setup(tmp_path, monkeypatch, **kw):
    monkeypatch.chdir(tmp_path)
    os.makedirs("protmodels"); os.makedirs("models/prot")
    open("protmodels/prot.pdb", "w").write(PDB)
    open("models/prot/prot-LIG-0.pdb", "w").write(PDB)
    open("input.yaml", "w").write('chain: "L"\nresname: "LIG"\nseed: 1\n')
    m = prepare_proteins.proteinModels("protmodels")
    jobs = m.setUpPELECalculation("pele", "models", "input.yaml", energy_by_residue=True,
                                  energy_by_residue_type="all", equilibration=False,
                                  iterations=1, steps=1, use_peleffy=False, cpus=4, **kw)
    (line,) = [l for l in jobs[0].splitlines() if "_addEnergyByResidueToPELEconf.py" in l]
    return line.split()[2:]


def _parse(argv):
    # Mirrors the argparse definition of prepare_proteins/scripts/addEnergyByResidueToPELEconf.py,
    # which parses at import time and cannot be imported here.
    p = argparse.ArgumentParser()
    p.add_argument("pele_output")
    p.add_argument("--energy_type")
    p.add_argument("--peptide", action="store_true")
    p.add_argument("--ligand_index", default=1)
    p.add_argument("--ligand_energy_groups")
    p.add_argument("--new_version", action="store_true")
    return p.parse_args(argv)


def test_ebr_command_with_new_flag(tmp_path, monkeypatch):
    args = _parse(_setup(tmp_path, monkeypatch, ebr_new_flag=True))
    assert args.energy_type == "all" and args.new_version is True


def test_ebr_command_without_new_flag(tmp_path, monkeypatch):
    args = _parse(_setup(tmp_path, monkeypatch, ebr_new_flag=False))
    assert args.energy_type == "all" and args.new_version is False


def _job(tmp_path, monkeypatch, **kw):
    monkeypatch.chdir(tmp_path)
    os.makedirs("protmodels"); os.makedirs("models/prot")
    open("protmodels/prot.pdb", "w").write(PDB)
    open("models/prot/prot-LIG-0.pdb", "w").write(PDB)
    open("input.yaml", "w").write('chain: "L"\nresname: "LIG"\nseed: 1\n')
    m = prepare_proteins.proteinModels("protmodels")
    (job,) = m.setUpPELECalculation("pele", "models", "input.yaml", energy_by_residue=True,
                                    energy_by_residue_type="all", ebr_new_flag=True, equilibration=False,
                                    ligand_equilibration_cst=False,
                                    iterations=1, steps=1, use_peleffy=False, cpus=4, **kw)
    return job.splitlines()


def _check_ebr_then_restart(lines):
    # debug setup run, then the EBR edit, then the restart run that executes PELE
    runs = [i for i, l in enumerate(lines) if "pele_platform.main" in l]
    ebr = [i for i, l in enumerate(lines) if "_addEnergyByResidueToPELEconf.py" in l]
    assert [lines[i].split()[-1] for i in runs] == ["input.yaml", "input_restart.yaml"], lines
    assert len(ebr) == 1 and runs[0] < ebr[0] < runs[1]
    assert os.path.exists("pele/prot-LIG/input_restart.yaml")
    assert "debug: true" in open("pele/prot-LIG/input.yaml").read()
    restart = open("pele/prot-LIG/input_restart.yaml").read()
    assert "restart: true" in restart and "debug: true" not in restart


def test_ebr_alone_still_runs_pele(tmp_path, monkeypatch):
    # No other pele.conf modifier (constraint_level=None): EBR must still trigger the restart run.
    _check_ebr_then_restart(_job(tmp_path, monkeypatch, constraint_level=None))


def test_ebr_with_constraint_correction(tmp_path, monkeypatch):
    lines = _job(tmp_path, monkeypatch)                  # default constraint_level=1
    _check_ebr_then_restart(lines)
    assert sum("pele_platform.main input_restart.yaml" in l for l in lines) == 1
