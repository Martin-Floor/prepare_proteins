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
