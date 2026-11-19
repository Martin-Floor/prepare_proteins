import json
import subprocess

import pytest

from prepare_proteins import sequenceModels


def test_bioemu2_equilibrium_launcher(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    executable = tmp_path / "bioemu2 env" / "bioemu2"
    executable.parent.mkdir()
    executable.write_text(
        '#!/usr/bin/env bash\n'
        'printf "%s\\n" "$BIOEMU2_MSA_CACHE" "$@" > received_args\n'
    )
    executable.chmod(0o755)
    checkpoint = tmp_path / "local weights" / "checkpoint.ckpt"
    cache = tmp_path / "msa cache"
    models = sequenceModels({"control model": "GYDPETGTWG", "other": "ACDE"})

    jobs = models.setUpBioEmu2(
        "job root",
        models="control model",
        num_samples=4,
        batch_size=2,
        seed=0,
        num_steps=5,
        bioemu2_executable=executable,
        checkpoint_path=checkpoint,
        msa_cache_dir=cache,
    )

    assert len(jobs) == 1
    subprocess.run(["bash", "-c", jobs[0]], check=True)
    model_folder = tmp_path / "job root" / "control model"
    assert json.loads((model_folder / "system.yaml").read_text()) == {
        "entities": [
            {"entity_type": "protein", "asym_ids": ["A"], "sequence": "GYDPETGTWG"}
        ],
        "bonds": [],
    }
    assert (model_folder / "received_args").read_text().splitlines() == [
        str(cache), "sample-equilibrium", "--system", "system.yaml",
        "--out", "output", "--num-samples", "4", "--batch-size", "2",
        "--seed", "0", "--num-steps", "5", "--checkpoint-path", str(checkpoint),
    ]
    assert not (tmp_path / "job root" / "other").exists()


def test_bioemu2_structure_reuses_only_matching_job_inputs(tmp_path):
    models = sequenceModels({"complex": {"A": "acde", "B2": "FGHI"}})
    jobs = models.setUpBioEmu2(tmp_path, mode="structure")
    model_folder = tmp_path / "complex"
    system = json.loads((model_folder / "system.yaml").read_text())
    assert system["entities"] == [
        {"entity_type": "protein", "asym_ids": ["A"], "sequence": "ACDE"},
        {"entity_type": "protein", "asym_ids": ["B2"], "sequence": "FGHI"},
    ]
    assert "bioemu2 predict-structure " in (model_folder / "run.sh").read_text()
    assert models.setUpBioEmu2(tmp_path, mode="structure") == jobs
    with pytest.raises(FileExistsError, match="run.sh"):
        models.setUpBioEmu2(tmp_path, num_samples=16, mode="structure")
    models.sequences["complex"]["A"] = "AAAA"
    with pytest.raises(FileExistsError, match="system.yaml"):
        models.setUpBioEmu2(tmp_path, mode="structure")
    assert json.loads((model_folder / "system.yaml").read_text()) == system


def test_bioemu2_assigns_chain_ids_to_sequence_lists(tmp_path):
    models = sequenceModels({"complex": ["ACDE", None, "FGHI"]})
    models.setUpBioEmu2(tmp_path)

    system = json.loads((tmp_path / "complex" / "system.yaml").read_text())
    assert [(entity["asym_ids"], entity["sequence"]) for entity in system["entities"]] == [
        (["A"], "ACDE"),
        (["C"], "FGHI"),
    ]


@pytest.mark.parametrize(
    "options, message",
    [
        ({"num_samples": 0}, "num_samples"),
        ({"batch_size": True}, "batch_size"),
        ({"num_steps": 0}, "num_steps"),
        ({"seed": 2.5}, "seed"),
        ({"mode": "ensemble"}, "mode"),
    ],
)
def test_bioemu2_rejects_invalid_settings(tmp_path, options, message):
    with pytest.raises(ValueError, match=message):
        sequenceModels({"control": "ACDE"}).setUpBioEmu2(tmp_path, **options)
    assert not list(tmp_path.iterdir())


def test_bioemu2_cache_dir_sets_every_upstream_cache(tmp_path, monkeypatch):
    """All four upstream caches must be redirected, not just the MSA one.

    Each defaults beneath ~/.cache/bioemu2 on the execution host, which on a cluster writes into a
    quota-limited home directory.
    """
    monkeypatch.chdir(tmp_path)
    executable = tmp_path / "bioemu2"
    executable.write_text(
        '#!/usr/bin/env bash\n'
        'printf "%s\\n" "$BIOEMU2_MSA_CACHE" "$BIOEMU2_EMBEDS_CACHE" '
        '"$BIOEMU2_CCD_CACHE" "$BIOEMU2_TEMPLATE_CACHE" > received_env\n'
    )
    executable.chmod(0o755)
    models = sequenceModels({"m": "GYDPETGTWG"})

    jobs = models.setUpBioEmu2(
        "job root", num_samples=2, bioemu2_executable=executable, cache_dir=tmp_path / "caches"
    )
    subprocess.run(["bash", "-c", jobs[0]], check=True)

    received = (tmp_path / "job root" / "m" / "received_env").read_text().split("\n")
    root = str(tmp_path / "caches")
    assert received[0] == f"{root}/colabfold_msa"
    assert received[1] == f"{root}/embeds"
    assert received[2] == f"{root}/ccd"
    assert received[3] == f"{root}/templates"


def test_bioemu2_msa_cache_dir_overrides_cache_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    executable = tmp_path / "bioemu2"
    executable.write_text(
        '#!/usr/bin/env bash\n'
        'printf "%s\\n" "$BIOEMU2_MSA_CACHE" "$BIOEMU2_CCD_CACHE" > received_env\n'
    )
    executable.chmod(0o755)
    models = sequenceModels({"m": "GYDPETGTWG"})

    jobs = models.setUpBioEmu2(
        "job root",
        num_samples=2,
        bioemu2_executable=executable,
        cache_dir=tmp_path / "caches",
        msa_cache_dir=tmp_path / "explicit msa",
    )
    subprocess.run(["bash", "-c", jobs[0]], check=True)

    received = (tmp_path / "job root" / "m" / "received_env").read_text().split("\n")
    assert received[0] == str(tmp_path / "explicit msa")
    assert received[1] == str(tmp_path / "caches" / "ccd")


def test_bioemu2_sampler_and_physicality_filter_recorded(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    executable = tmp_path / "bioemu2"
    executable.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > received_args\n')
    executable.chmod(0o755)
    models = sequenceModels({"m": "GYDPETGTWG"})

    jobs = models.setUpBioEmu2(
        "job root",
        num_samples=2,
        bioemu2_executable=executable,
        sampler="edm",
        physicality_filter="high_quality",
    )
    subprocess.run(["bash", "-c", jobs[0]], check=True)

    received = (tmp_path / "job root" / "m" / "received_args").read_text().split("\n")
    assert "--sampler" in received and received[received.index("--sampler") + 1] == "edm"
    assert "--physicality-filter" in received
    assert received[received.index("--physicality-filter") + 1] == "high_quality"
    # the launcher is the record of effective settings
    launcher = (tmp_path / "job root" / "m" / "run.sh").read_text()
    assert "--sampler edm" in launcher and "--physicality-filter high_quality" in launcher


@pytest.mark.parametrize("bad", ["", 3, True])
def test_bioemu2_rejects_invalid_sampler(tmp_path, bad):
    models = sequenceModels({"m": "GYDPETGTWG"})
    with pytest.raises(ValueError):
        models.setUpBioEmu2(tmp_path / "job", num_samples=2, sampler=bad)


# ---------------------------------------------------------------------------
# Named systems: the native BioEmu 2 schema, system YAML files, and PDB IDs.
# ---------------------------------------------------------------------------

MIXED_SYSTEM = {
    "entities": [
        {
            "entity_type": "protein",
            "asym_ids": ["A", "B"],
            "sequence": "GSHMTSRRWFHPNITGVEAENLLL",
            "mods": [{"res_id": 7, "ccd_code": "SEP"}],
        },
        {"entity_type": "rna", "sequence": "GCAUAGC", "asym_ids": "C"},
        {"entity_type": "ligand", "ccd_code": "HEM", "asym_ids": "D"},
        {"entity_type": "ligand", "smiles": "CC1=CC=CC=C1", "asym_ids": "lig1"},
        {
            "entity_type": "branched",
            "asym_ids": ["G"],
            "mon_seq": [{"ccd_code": "NAG"}, {"ccd_code": "NAG"}],
        },
    ],
    "bonds": [
        {
            "atom1": {"name": "SG", "res_name": "CYS", "res_id": 3, "asym_id": "A"},
            "atom2": {"name": "C1", "res_name": "NAG", "res_id": 1, "asym_id": "G"},
        }
    ],
    "asym_id_to_author_id": {"A": "A", "B": "P", "C": "R", "D": "H", "lig1": "L", "G": "N"},
    "contacts": [
        {
            "token1": {"asym_id": "A", "res_id": 12},
            "token2": {"asym_id": "D", "atom_name": "FE"},
            "max_distance": 6.0,
        }
    ],
}


def _stand_in(path, body='printf "%s\\n" "$@" > received_args\n'):
    """A bash stand-in for the BioEmu 2 CLI that records its own argument vector."""
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(0o755)
    return path


def test_bioemu2_native_system_mapping_is_written_verbatim(tmp_path):
    """Every field of the native schema must survive, including the ones upstream owns.

    The wrapper checks only the top-level shape: chemistry, bond and contact validation
    belong to upstream's System, entity and Contact models.
    """
    models = sequenceModels({})

    jobs = models.setUpBioEmu2(tmp_path, systems={"mixed": MIXED_SYSTEM}, num_samples=4)

    assert len(jobs) == 1
    system = json.loads((tmp_path / "mixed" / "system.yaml").read_text())
    assert system == MIXED_SYSTEM
    assert list(system) == ["entities", "bonds", "asym_id_to_author_id", "contacts"]
    launcher = (tmp_path / "mixed" / "run.sh").read_text()
    assert "sample-equilibrium --system system.yaml --out output --num-samples 4" in launcher


def test_bioemu2_named_systems_do_not_pull_in_the_sequence_models(tmp_path):
    models = sequenceModels({"seq_only": "ACDE"})

    jobs = models.setUpBioEmu2(tmp_path, systems={"mixed": MIXED_SYSTEM})

    assert len(jobs) == 1
    assert not (tmp_path / "seq_only").exists()
    # ... and the two sources can still be combined explicitly.
    other = tmp_path / "both"
    assert len(models.setUpBioEmu2(other, models=["seq_only"], systems={"mixed": MIXED_SYSTEM})) == 2
    assert (other / "seq_only" / "system.yaml").is_file()
    assert (other / "mixed" / "system.yaml").is_file()


def test_bioemu2_system_yaml_path_is_staged_byte_for_byte(tmp_path):
    """A system YAML keeps its comments and formatting: it is copied, not rewritten."""
    source = tmp_path / "myoglobin 101m.yaml"
    source.write_text(
        "# Sperm whale myoglobin with bound heme.\n"
        "entities:\n"
        "  - entity_type: protein\n"
        "    sequence: MVLSEGEWQLVLHVWAKVEAD\n"
        "    asym_ids: A\n"
        "  - entity_type: ligand\n"
        "    ccd_code: HEM\n"
        "    asym_ids: B\n"
    )
    models = sequenceModels({})

    models.setUpBioEmu2(tmp_path / "jobs", systems={"myoglobin": source}, mode="structure")

    staged = tmp_path / "jobs" / "myoglobin" / "system.yaml"
    assert staged.read_bytes() == source.read_bytes()
    assert "predict-structure --system system.yaml" in (
        tmp_path / "jobs" / "myoglobin" / "run.sh"
    ).read_text()


def test_bioemu2_unstaged_inputs_reference_the_execution_host(tmp_path):
    """stage_inputs=False is the route for files that only exist where the job runs."""
    models = sequenceModels({})

    models.setUpBioEmu2(
        tmp_path / "jobs",
        systems={"remote": "/gpfs/projects/systems/remote system.yaml"},
        stage_inputs=False,
    )

    model_folder = tmp_path / "jobs" / "remote"
    assert sorted(p.name for p in model_folder.iterdir()) == ["run.sh"]
    assert (
        "--system '/gpfs/projects/systems/remote system.yaml'"
        in (model_folder / "run.sh").read_text()
    )


def test_bioemu2_pdb_id_jobs_carry_only_the_launcher(tmp_path):
    models = sequenceModels({})

    jobs = models.setUpBioEmu2(tmp_path, pdb_ids={"myoglobin": " 101M "}, num_samples=2)

    assert len(jobs) == 1
    model_folder = tmp_path / "myoglobin"
    assert sorted(p.name for p in model_folder.iterdir()) == ["run.sh"]
    launcher = (model_folder / "run.sh").read_text()
    assert "--pdb-id 101M --out output --num-samples 2" in launcher
    assert "--system" not in launcher


@pytest.mark.parametrize(
    "system, message",
    [
        ({"entities": [], "bonds": []}, "entities"),
        ({"entities": [{"entity_type": "protein"}], "mode": "equilibrium"}, "mode"),
        ({"entities": [{"entity_type": "protein"}], "msa": "a.a3m"}, "msa"),
        ([{"entity_type": "protein"}], "mapping"),
        ({"entities": [{"entity_type": "protein", "sequence": object()}]}, "serializ"),
    ],
)
def test_bioemu2_rejects_malformed_native_systems(tmp_path, system, message):
    with pytest.raises((ValueError, TypeError), match=message):
        sequenceModels({}).setUpBioEmu2(tmp_path, systems={"broken": system})
    assert not list(tmp_path.iterdir())


def test_bioemu2_rejects_a_name_defined_by_two_sources(tmp_path):
    models = sequenceModels({"clash": "ACDE"})
    with pytest.raises(ValueError, match="both"):
        models.setUpBioEmu2(tmp_path, models=["clash"], systems={"clash": MIXED_SYSTEM})
    with pytest.raises(ValueError, match="both"):
        models.setUpBioEmu2(tmp_path, systems={"x": MIXED_SYSTEM}, pdb_ids={"x": "101M"})
    assert not list(tmp_path.iterdir())


# ---------------------------------------------------------------------------
# Propagation.
# ---------------------------------------------------------------------------


def _x0_inputs(tmp_path):
    cif = tmp_path / "start.cif"
    cif.write_text("data_x0\n_atom_site.id\n1\n")
    xtc = tmp_path / "start.xtc"
    xtc.write_bytes(bytes(range(256)) * 4)  # binary, so staging must copy bytes
    return cif, xtc


def test_bioemu2_propagate_from_one_structure_dispatches_num_samples(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    executable = _stand_in(tmp_path / "bioemu2")
    cif, _ = _x0_inputs(tmp_path)
    models = sequenceModels({"ake": "MRIILLGAPGAGKGTQ"})

    jobs = models.setUpBioEmu2(
        "jobs",
        num_samples=4,
        mode="propagate",
        bioemu2_executable=executable,
        x0_cif=cif,
        lag_time_ns=10,
    )

    subprocess.run(["bash", "-c", jobs[0]], check=True)
    model_folder = tmp_path / "jobs" / "ake"
    assert (model_folder / "x0.cif").read_bytes() == cif.read_bytes()
    assert (model_folder / "received_args").read_text().splitlines() == [
        "propagate", "--system", "system.yaml", "--out", "output",
        "--num-samples", "4", "--x0-cif", "x0.cif", "--lag-time-ns", "10.0",
    ]


def test_bioemu2_propagate_from_a_trajectory_omits_num_samples(tmp_path, monkeypatch):
    """One endpoint per input frame: upstream takes exactly one of --x0-xtc and --num-samples."""
    monkeypatch.chdir(tmp_path)
    executable = _stand_in(tmp_path / "bioemu2")
    cif, xtc = _x0_inputs(tmp_path)
    models = sequenceModels({"ake": "MRIILLGAPGAGKGTQ"})

    jobs = models.setUpBioEmu2(
        "jobs",
        mode="propagate",
        bioemu2_executable=executable,
        x0_cif=cif,
        x0_xtc=xtc,
        lag_time_ns=2.5,
        batch_size=8,
    )

    subprocess.run(["bash", "-c", jobs[0]], check=True)
    model_folder = tmp_path / "jobs" / "ake"
    assert (model_folder / "x0.xtc").read_bytes() == xtc.read_bytes()
    received = (model_folder / "received_args").read_text().splitlines()
    assert "--num-samples" not in received
    assert received[-6:] == [
        "--x0-cif", "x0.cif", "--x0-xtc", "x0.xtc", "--lag-time-ns", "2.5",
    ]


def test_bioemu2_propagate_derives_the_system_from_x0_cif(tmp_path):
    """systems={name: None} is the no---system case that propagate answers from --x0-cif."""
    cif, _ = _x0_inputs(tmp_path)

    sequenceModels({}).setUpBioEmu2(
        tmp_path / "jobs",
        mode="propagate",
        systems={"from_cif": None},
        x0_cif=cif,
        lag_time_ns=1,
        num_samples=2,
    )

    model_folder = tmp_path / "jobs" / "from_cif"
    assert sorted(p.name for p in model_folder.iterdir()) == ["run.sh", "x0.cif"]
    launcher = (model_folder / "run.sh").read_text()
    assert "--system" not in launcher and "--pdb-id" not in launcher
    assert "propagate --out output --num-samples 2 --x0-cif x0.cif --lag-time-ns 1.0" in launcher


def test_bioemu2_per_model_assets_take_a_mapping(tmp_path):
    cif_one, xtc = _x0_inputs(tmp_path)
    cif_two = tmp_path / "other.cif"
    cif_two.write_text("data_other\n")
    models = sequenceModels({"a": "ACDE", "b": "FGHI"})

    models.setUpBioEmu2(
        tmp_path / "jobs",
        mode="propagate",
        x0_cif={"a": cif_one, "b": cif_two},
        x0_xtc={"a": xtc},
        lag_time_ns=1,
    )

    assert (tmp_path / "jobs" / "a" / "x0.cif").read_bytes() == cif_one.read_bytes()
    assert (tmp_path / "jobs" / "b" / "x0.cif").read_bytes() == cif_two.read_bytes()
    # The XTC was given for "a" only, so the sample-count rule resolves per model:
    # "a" takes one endpoint per frame, "b" falls back to the default count.
    assert not (tmp_path / "jobs" / "b" / "x0.xtc").exists()
    assert "--num-samples" not in (tmp_path / "jobs" / "a" / "run.sh").read_text()
    assert "--num-samples 8" in (tmp_path / "jobs" / "b" / "run.sh").read_text()


@pytest.mark.parametrize(
    "options, message",
    [
        ({"mode": "propagate", "lag_time_ns": 1}, "x0_cif"),
        ({"mode": "propagate"}, "lag_time_ns"),
        ({"mode": "propagate", "lag_time_ns": 0}, "lag_time_ns"),
        ({"mode": "propagate", "lag_time_ns": "10"}, "lag_time_ns"),
        ({"lag_time_ns": 1}, "propagate"),
        ({"x0_xtc": "start.xtc"}, "propagate"),
        ({"systems": {"m": None}}, "propagate"),
    ],
)
def test_bioemu2_rejects_misplaced_propagation_options(tmp_path, options, message):
    with pytest.raises(ValueError, match=message):
        sequenceModels({"m": "ACDE"}).setUpBioEmu2(tmp_path, **options)
    assert not list(tmp_path.iterdir())


def test_bioemu2_propagation_takes_one_of_num_samples_and_x0_xtc(tmp_path):
    cif, xtc = _x0_inputs(tmp_path)
    with pytest.raises(ValueError, match="exactly one"):
        sequenceModels({"m": "ACDE"}).setUpBioEmu2(
            tmp_path / "jobs",
            num_samples=4,
            mode="propagate",
            x0_cif=cif,
            x0_xtc=xtc,
            lag_time_ns=1,
        )
    assert not (tmp_path / "jobs").exists()


def test_bioemu2_missing_local_input_is_reported_at_setup(tmp_path):
    with pytest.raises(FileNotFoundError, match="x0_cif"):
        sequenceModels({"m": "ACDE"}).setUpBioEmu2(
            tmp_path / "jobs", mode="propagate", x0_cif=tmp_path / "absent.cif", lag_time_ns=1
        )


# ---------------------------------------------------------------------------
# Steering, checkpoints and speed options.
# ---------------------------------------------------------------------------


def test_bioemu2_potentials_are_staged_for_a_steered_sampler(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    executable = _stand_in(tmp_path / "bioemu2")
    potentials = tmp_path / "potentials.yaml"
    potentials.write_text("potentials:\n  - _target_: bioemu2.denoising.steering.potentials.X\n")
    models = sequenceModels({"m": "GYDPETGTWG"})

    jobs = models.setUpBioEmu2(
        "jobs",
        num_samples=2,
        bioemu2_executable=executable,
        sampler="edm_fk",
        potentials=potentials,
    )
    subprocess.run(["bash", "-c", jobs[0]], check=True)

    model_folder = tmp_path / "jobs" / "m"
    assert (model_folder / "potentials.yaml").read_bytes() == potentials.read_bytes()
    received = (model_folder / "received_args").read_text().splitlines()
    assert received[received.index("--potentials") + 1] == "potentials.yaml"
    assert received[received.index("--sampler") + 1] == "edm_fk"


@pytest.mark.parametrize("sampler", [None, "edm"])
def test_bioemu2_potentials_require_a_steered_sampler(tmp_path, sampler):
    """Upstream's _load_potentials() rejects this pairing; catch it before the job is written."""
    potentials = tmp_path / "potentials.yaml"
    potentials.write_text("potentials: []\n")
    with pytest.raises(ValueError, match="potentials requires sampler"):
        sequenceModels({"m": "ACDE"}).setUpBioEmu2(
            tmp_path / "jobs", sampler=sampler, potentials=potentials
        )
    assert not (tmp_path / "jobs").exists()


def test_bioemu2_named_checkpoint_and_cache_dir_dispatch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    executable = _stand_in(tmp_path / "bioemu2")
    models = sequenceModels({"m": "GYDPETGTWG"})

    jobs = models.setUpBioEmu2(
        "jobs",
        num_samples=2,
        bioemu2_executable=executable,
        checkpoint="bioemu2-preview",
        checkpoint_cache_dir=tmp_path / "hf cache",
        precision="32-true",
        matmul_precision="highest",
        compile_denoiser=True,
    )
    subprocess.run(["bash", "-c", jobs[0]], check=True)

    received = (tmp_path / "jobs" / "m" / "received_args").read_text().splitlines()
    assert received[received.index("--checkpoint") + 1] == "bioemu2-preview"
    assert received[received.index("--checkpoint-cache-dir") + 1] == str(tmp_path / "hf cache")
    assert received[received.index("--precision") + 1] == "32-true"
    assert received[received.index("--matmul-precision") + 1] == "highest"
    assert received[-1] == "--compile-denoiser"


@pytest.mark.parametrize(
    "options, message",
    [
        ({"checkpoint": "bioemu2-preview", "checkpoint_path": "ckpt"}, "not both"),
        ({"checkpoint_cache_dir": "cache", "checkpoint_path": "ckpt"}, "cannot be combined"),
        ({"checkpoint": ""}, "checkpoint"),
        ({"precision": 32}, "precision"),
        ({"matmul_precision": ""}, "matmul_precision"),
        ({"compile_denoiser": "yes"}, "compile_denoiser"),
    ],
)
def test_bioemu2_rejects_conflicting_runtime_options(tmp_path, options, message):
    with pytest.raises(ValueError, match=message):
        sequenceModels({"m": "ACDE"}).setUpBioEmu2(tmp_path, **options)
    assert not list(tmp_path.iterdir())


# ---------------------------------------------------------------------------
# Reuse.
# ---------------------------------------------------------------------------


def test_bioemu2_resume_compares_every_staged_input(tmp_path):
    """A changed staged asset must preserve the job instead of overwriting it."""
    cif, xtc = _x0_inputs(tmp_path)
    models = sequenceModels({"m": "ACDE"})
    options = dict(
        mode="propagate", x0_cif=cif, x0_xtc=xtc, lag_time_ns=1, models=["m"]
    )

    jobs = models.setUpBioEmu2(tmp_path / "jobs", **options)
    assert models.setUpBioEmu2(tmp_path / "jobs", **options) == jobs

    xtc.write_bytes(b"different frames")
    with pytest.raises(FileExistsError, match="x0.xtc"):
        models.setUpBioEmu2(tmp_path / "jobs", **options)
    # The staged job is unchanged.
    assert (tmp_path / "jobs" / "m" / "x0.xtc").read_bytes() == bytes(range(256)) * 4


def test_bioemu2_resume_detects_a_changed_native_system(tmp_path):
    models = sequenceModels({})
    jobs = models.setUpBioEmu2(tmp_path, systems={"mixed": MIXED_SYSTEM})
    assert models.setUpBioEmu2(tmp_path, systems={"mixed": MIXED_SYSTEM}) == jobs

    changed = json.loads(json.dumps(MIXED_SYSTEM))
    changed["contacts"][0]["max_distance"] = 8.0
    with pytest.raises(FileExistsError, match="system.yaml"):
        models.setUpBioEmu2(tmp_path, systems={"mixed": changed})


def test_bioemu2_asset_mapping_rejects_unselected_models(tmp_path):
    with pytest.raises(ValueError, match="not selected"):
        sequenceModels({"m": "ACDE"}).setUpBioEmu2(
            tmp_path, mode="propagate", x0_cif={"other": "x.cif"}, lag_time_ns=1
        )


def test_bioemu2_stages_a_real_trajectory_byte_for_byte(tmp_path):
    """The propagation input path, exercised with a genuine XTC and no inference."""
    mdtraj = pytest.importorskip("mdtraj")
    import numpy as np

    topology = mdtraj.Topology()
    chain = topology.add_chain()
    for index in range(4):
        residue = topology.add_residue("ALA", chain, resSeq=index + 1)
        topology.add_atom("CA", mdtraj.core.element.carbon, residue)
    frames = mdtraj.Trajectory(
        xyz=np.linspace(0.0, 1.0, 12 * 4 * 3).reshape(12, 4, 3).astype("float32"),
        topology=topology,
    )
    cif, _ = _x0_inputs(tmp_path)
    xtc = tmp_path / "real start.xtc"
    frames.save_xtc(str(xtc))
    models = sequenceModels({"m": "AAAA"})

    models.setUpBioEmu2(
        tmp_path / "jobs", mode="propagate", x0_cif=cif, x0_xtc=xtc, lag_time_ns=1
    )

    staged = tmp_path / "jobs" / "m" / "x0.xtc"
    assert staged.read_bytes() == xtc.read_bytes()
    # mdtraj reads the staged copy back, so the file is a usable trajectory.
    assert mdtraj.load(str(staged), top=topology).n_frames == frames.n_frames


def test_bioemu2_resume_compares_beyond_the_first_chunk(tmp_path):
    """Staged inputs are compared in bounded chunks, so a late difference must still be seen."""
    cif, _ = _x0_inputs(tmp_path)
    xtc = tmp_path / "start.xtc"
    payload = bytearray(b"\xa5" * (3 * (1 << 20) + 17))
    xtc.write_bytes(payload)
    models = sequenceModels({"m": "ACDE"})
    options = dict(mode="propagate", x0_cif=cif, x0_xtc=xtc, lag_time_ns=1)

    jobs = models.setUpBioEmu2(tmp_path / "jobs", **options)
    assert models.setUpBioEmu2(tmp_path / "jobs", **options) == jobs

    payload[-1] = 0x00  # same size, differs only in the final chunk
    xtc.write_bytes(payload)
    with pytest.raises(FileExistsError, match="x0.xtc"):
        models.setUpBioEmu2(tmp_path / "jobs", **options)
