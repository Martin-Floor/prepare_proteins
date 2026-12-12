"""
Run several batches of input structures with one prepared PELE calculation.

pele_platform prepares a calculation folder (templates, pele.conf, adaptive.conf). Structures with the
same atoms as the prepared system can then be evaluated without preparing them again: for each batch
folder this script writes a copy of adaptive.conf that lists the batch structures and its own output
path, and calls AdaptivePELE once. All batches run in this one python process.

Run it from the folder that holds adaptive.conf and pele.conf. For every batch folder NAME it writes
adaptive_NAME.conf and output_NAME/, and it stops at the first batch that does not give one report per
structure.
"""
import argparse
import glob
import json
import os
import time


def atomKeys(pdb):
    """Ordered (chain, residue number, residue name, atom name) of the atoms in a PDB file."""
    with open(pdb) as f:
        return [(l[21], l[22:27], l[17:20], l[12:16]) for l in f if l.startswith(("ATOM", "HETATM"))]


def batchConfiguration(adaptive_conf, structures, output_path, max_processors):
    """Copy of the adaptive configuration for one batch. The input dictionary is not modified."""
    processors = len(structures) + 1  # AdaptivePELE keeps one processor as master
    if processors > max_processors:
        raise ValueError("%s structures need %s processors, only %s available"
                         % (len(structures), processors, max_processors))
    conf = json.loads(json.dumps(adaptive_conf))
    conf["generalParams"]["restart"] = False
    conf["generalParams"]["outputPath"] = output_path
    conf["generalParams"]["initialStructures"] = structures
    conf["simulation"]["params"]["processors"] = processors
    return conf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batches", nargs="+", help="Folders with the PDB files of each batch")
    parser.add_argument("--processors", type=int, required=True, help="MPI tasks available in the job")
    args = parser.parse_args()

    with open("adaptive.conf") as f:
        adaptive_conf = json.load(f)
    reference = atomKeys(adaptive_conf["generalParams"]["initialStructures"][0])

    # Check every batch before running any
    runs = []
    for folder in args.batches:
        name = os.path.basename(os.path.normpath(folder))
        structures = sorted(os.path.abspath(p) for p in glob.glob(os.path.join(folder, "*.pdb")))
        if not structures:
            raise ValueError("No PDB files in %s" % folder)
        for s in structures:
            if atomKeys(s) != reference:
                raise ValueError("%s does not have the atoms of the prepared system" % s)
        output_path = "output_" + name
        if os.path.exists(output_path) or output_path in [r[2] for r in runs]:
            raise ValueError("%s already exists or is repeated" % output_path)
        runs.append((name, structures, output_path,
                     batchConfiguration(adaptive_conf, structures, output_path, args.processors)))

    from AdaptivePELE import adaptiveSampling

    for name, structures, output_path, conf in runs:
        conf_file = "adaptive_%s.conf" % name
        with open(conf_file, "w") as f:
            json.dump(conf, f, indent=4)
        start = time.time()
        adaptiveSampling.main(conf_file)
        reports = glob.glob(os.path.join(output_path, "0", "report_*"))
        if len(reports) != len(structures):
            raise RuntimeError("Batch %s: %s reports for %s structures" % (name, len(reports), len(structures)))
        print("BATCH %s structures %s seconds %.1f" % (name, len(structures), time.time() - start), flush=True)


if __name__ == "__main__":
    main()
