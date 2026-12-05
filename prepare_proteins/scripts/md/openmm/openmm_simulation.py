try:
    import openmm as omm
    from openmm import unit as u
    from openmm.app import *
except Exception:  # pragma: no cover - fallback for older installs
    from simtk import openmm as omm
    from simtk import unit as u
    from simtk.openmm.app import *
import argparse
import json
import time
import re
import os
import sys
import traceback

# Argument parsing
parser = argparse.ArgumentParser()
parser.add_argument('input_prmtop', help='Path to the input topology file.')
parser.add_argument('input_inpcrd', help='Path to the input coordinates file.')
parser.add_argument('simulation_time', help='Total simulation time in ns.')
parser.add_argument('--chunk_size', default=100, help='Chunk size in simulation time (ns) for output report files (data and dcd).')
parser.add_argument('--temperature', default=300.0, help='Temperature in K.')
parser.add_argument('--collision_rate', default=1.0, help='Langevin integrator collision rate (1/ps).')
parser.add_argument('--time_step', default=0.002, help='Simulation time step in ps.')
parser.add_argument('--dcd_report_time', default=100, help='DCD report interval in ps.')
parser.add_argument('--data_report_time', default=100, help='Simulation data report interval in ps.')
parser.add_argument('--nvt_time', type=float, default=0.1, help='NVT equilibration time in ns.')
parser.add_argument('--npt_time', type=float, default=0.2, help='NPT equilibration time in ns.')
parser.add_argument('--nvt_temp_scaling_steps', type=int, default=50, help='Number of iterations for NVT temperature scaling.')
parser.add_argument('--npt_restraint_scaling_steps', type=int, default=50, help='Number of iterations for NPT restraint scaling.')
parser.add_argument('--restraint_constant', type=float, default=100.0, help='Force constant for positional restraints (kcal/mol/Å²).')
parser.add_argument('--equilibration_data_report_time', type=float, default=1.0, help='Data report interval during equilibration in ps.')
parser.add_argument('--equilibration_dcd_report_time', type=float, default=0.0, help='DCD report interval during equilibration in ps (0 disables reporting).')
parser.add_argument('--restraint_residue_pairs_json', help='Optional JSON file describing the heavy-atom restraint selection during equilibration. Accepted forms are [["A", 1], ["B", 2], ...], {"residue_pairs": [["A", 1], ...]}, or {"residue_ids": [1, 2, ...]} for topology-wide residue IDs. By default all heavy atoms are restrained.')
parser.add_argument('--seed', type=int, help='Seed for initial velocities (int)')
parser.add_argument('--protein_floor_axis', type=int, default=None, choices=(0, 1, 2),
    help='Cartesian axis (0=x, 1=y, 2=z) for a flat-bottom floor restraint on the '
         'protein centre of mass.  The floor coordinate is set automatically as the '
         'midpoint between the initial protein COM and the partner (slab) centroid '
         'along this axis.  Disabled by default.  Requires '
         '--protein_floor_partner_residue_names.')
parser.add_argument('--protein_floor_k', type=float, default=10.0,
    help='Force constant for the protein COM floor restraint (kcal/mol/Å²). '
         'Only active when --protein_floor_axis is set. Default: 10.0.')
parser.add_argument('--protein_floor_partner_residue_names', default=None,
    help='Comma-separated residue names that form the partner molecule (slab), '
         'e.g. "ROH,4GB,0GB".  Used to distinguish slab atoms from protein atoms '
         'when computing the floor coordinate.')
parser.add_argument('--platform-name', default=os.environ.get('OPENMM_PLATFORM'), help='Optional OpenMM platform name (for example CUDA or OpenCL).')
parser.add_argument('--device-index', default=os.environ.get('OPENMM_DEVICE_INDEX'), help='Optional GPU device index or comma-separated list of device indices.')
parser.add_argument('--precision', default=os.environ.get('OPENMM_PRECISION'), help='Optional OpenMM precision mode (single, mixed, or double).')
parser.add_argument('--use-cpu-pme', default=os.environ.get('OPENMM_USE_CPU_PME'), help='Optional OpenMM UseCpuPme flag (true/false).')
parser.add_argument('--platform-property', action='append', default=[], help='Extra OpenMM platform property in key=value form. Can be supplied multiple times.')
parser.add_argument('--input_format', default='amber', choices=('amber', 'charmm'), help='Topology format for the supplied input files.')
parser.add_argument('--charmm-toppar', default=None, help='CHARMM toppar stream file required when --input_format charmm is used.')
parser.add_argument('--charmm-sysinfo', default=None, help='Optional CHARMM-GUI sysinfo.dat file used to set the periodic box for CHARMM inputs.')
args = parser.parse_args()

def _ns_to_steps(duration_ns, time_step_ps, label):
    """Convert a duration in nanoseconds to integration steps."""
    steps_float = (duration_ns * 1000.0) / time_step_ps
    if steps_float < 1:
        raise ValueError(f"{label} of {duration_ns} ns produces fewer than one integration step with a {time_step_ps} ps time step.")
    steps = int(round(steps_float))
    if steps <= 0:
        raise ValueError(f"{label} results in an invalid number of steps ({steps}).")
    return steps

def _interval_to_steps(interval_ps, time_step_ps, label, allow_zero=False):
    """Convert a reporting interval in picoseconds to integration steps."""
    if allow_zero and interval_ps == 0:
        return None
    steps_float = interval_ps / time_step_ps
    if steps_float < 1:
        raise ValueError(f"{label} of {interval_ps} ps is shorter than the integration time step ({time_step_ps} ps).")
    steps = int(round(steps_float))
    if steps <= 0:
        raise ValueError(f"{label} results in an invalid number of steps ({steps}).")
    return steps

def _split_steps(total_steps, segments, label):
    """Distribute total_steps across a number of segments ensuring each receives at least one step."""
    if segments < 1:
        raise ValueError(f"{label} must be at least 1.")
    if total_steps < segments:
        raise ValueError(f"{label} ({segments}) exceeds the available MD steps ({total_steps}). Reduce the number of segments or increase the simulation length.")
    base, remainder = divmod(total_steps, segments)
    return [base + (1 if i < remainder else 0) for i in range(segments)]

def _to_production_steps(step, equilibration_steps):
    if step is None:
        return None
    if step <= 0:
        return 0
    if step >= equilibration_steps:
        return step - equilibration_steps
    return step

def _normalize_platform_boolean(value, label):
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return "true"
    if normalized in {"0", "false", "no", "off"}:
        return "false"
    raise ValueError(f"{label} must be one of true/false/yes/no/on/off/1/0.")

def _parse_platform_properties(platform_name, device_index, precision, use_cpu_pme, extra_properties):
    properties = {}
    resolved_platform = platform_name.strip() if platform_name else None

    if device_index:
        properties["DeviceIndex"] = str(device_index).strip()
    if precision:
        properties["Precision"] = str(precision).strip()
    if use_cpu_pme is not None and str(use_cpu_pme).strip() != "":
        properties["UseCpuPme"] = _normalize_platform_boolean(use_cpu_pme, "use_cpu_pme")

    for item in extra_properties or []:
        if "=" not in item:
            raise ValueError(
                f"Platform property '{item}' is invalid. Use key=value syntax."
            )
        key, value = item.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise ValueError(
                f"Platform property '{item}' is invalid. Property names cannot be empty."
            )
        properties[key] = value

    if resolved_platform is None and properties:
        resolved_platform = "CUDA"

    return resolved_platform, properties


def _load_charmm_parameter_set(toppar_path):
    parameter_files = []
    toppar_root = os.path.dirname(os.path.abspath(toppar_path))
    with open(toppar_path, 'r', encoding='utf-8', errors='replace') as handle:
        for line in handle:
            if '!' in line:
                line = line.split('!', 1)[0]
            parameter_path = line.strip()
            if not parameter_path:
                continue
            parameter_files.append(os.path.normpath(os.path.join(toppar_root, parameter_path)))
    if not parameter_files:
        raise ValueError(f"No CHARMM parameter files were found in {toppar_path}.")
    return CharmmParameterSet(*parameter_files)


def _apply_charmm_box(psf, sysinfo_path):
    boxlx = boxly = boxlz = None
    try:
        with open(sysinfo_path, 'r', encoding='utf-8', errors='replace') as handle:
            sysinfo = json.load(handle)
        dimensions = sysinfo.get('dimensions', [])
        if len(dimensions) >= 3:
            boxlx, boxly, boxlz = map(float, dimensions[:3])
    except Exception:
        with open(sysinfo_path, 'r', encoding='utf-8', errors='replace') as handle:
            for line in handle:
                segments = line.split('=', 1)
                if len(segments) != 2:
                    continue
                key = segments[0].strip().upper()
                value = segments[1].strip()
                if key == 'BOXLX':
                    boxlx = float(value)
                elif key == 'BOXLY':
                    boxly = float(value)
                elif key == 'BOXLZ':
                    boxlz = float(value)
    if None in (boxlx, boxly, boxlz):
        raise ValueError(f"Could not read periodic box dimensions from {sysinfo_path}.")
    psf.setBox(boxlx * u.angstroms, boxly * u.angstroms, boxlz * u.angstroms)

# Validate and parse input parameters
try:
    input_topology_path = args.input_prmtop
    input_coordinate_path = args.input_inpcrd
    simulation_time = float(args.simulation_time)
    chunk_size = float(args.chunk_size)
    temperature = float(args.temperature)
    time_step = float(args.time_step)
    collision_rate = float(args.collision_rate)
    dcd_report_time = float(args.dcd_report_time)
    data_report_time = float(args.data_report_time)
    nvt_time = float(args.nvt_time)
    npt_time = float(args.npt_time)
    nvt_temp_scaling_steps = int(args.nvt_temp_scaling_steps)
    npt_restraint_scaling_steps = int(args.npt_restraint_scaling_steps)
    restraint_constant = float(args.restraint_constant)
    equilibration_data_report_time = float(args.equilibration_data_report_time)
    equilibration_dcd_report_time = float(args.equilibration_dcd_report_time)
    restraint_residue_pairs_json = args.restraint_residue_pairs_json
    seed = args.seed
    platform_name = args.platform_name
    device_index = args.device_index
    precision = args.precision
    use_cpu_pme = args.use_cpu_pme
    platform_properties = args.platform_property
    input_format = str(args.input_format).strip().lower()
    charmm_toppar = args.charmm_toppar
    charmm_sysinfo = args.charmm_sysinfo
    protein_floor_axis = args.protein_floor_axis
    protein_floor_k = float(args.protein_floor_k)
    protein_floor_partner_residue_names = (
        [n.strip() for n in args.protein_floor_partner_residue_names.split(",") if n.strip()]
        if args.protein_floor_partner_residue_names else []
    )

    if (simulation_time <= 0 or chunk_size <= 0 or temperature <= 0 or time_step <= 0 or
            collision_rate <= 0 or nvt_time <= 0 or npt_time <= 0 or restraint_constant < 0 or
            nvt_temp_scaling_steps < 1 or npt_restraint_scaling_steps < 1):
        raise ValueError("Simulation time, chunk size, temperature, time step, collision rate, equilibration times, scaling steps, and restraint constant must be positive values.")
    if dcd_report_time <= 0 or data_report_time <= 0 or equilibration_data_report_time <= 0 or equilibration_dcd_report_time < 0:
        raise ValueError("Report intervals must be positive values (set equilibration DCD to 0 to disable).")
    if input_format == 'charmm' and not charmm_toppar:
        raise ValueError("CHARMM inputs require --charmm-toppar.")
    if input_format == 'amber' and (charmm_toppar or charmm_sysinfo):
        raise ValueError("--charmm-toppar/--charmm-sysinfo can only be used with --input_format charmm.")
    platform_name, platform_properties = _parse_platform_properties(
        platform_name,
        device_index,
        precision,
        use_cpu_pme,
        platform_properties,
    )
except ValueError as e:
    print(f"Parameter error: {e}")
    exit(1)

try:
    total_steps = _ns_to_steps(simulation_time, time_step, "Simulation time")
    chunk_steps = _ns_to_steps(chunk_size, time_step, "Chunk size")
    nvt_steps = _ns_to_steps(nvt_time, time_step, "NVT time")
    npt_steps = _ns_to_steps(npt_time, time_step, "NPT time")
    equilibration_steps = nvt_steps + npt_steps
    equilibration_data_report_steps = _interval_to_steps(equilibration_data_report_time, time_step, "Equilibration data report time")
    equilibration_dcd_report_steps = _interval_to_steps(equilibration_dcd_report_time, time_step, "Equilibration DCD report time", allow_zero=True)
    production_data_report_steps = _interval_to_steps(data_report_time, time_step, "Data report time")
    production_dcd_report_steps = _interval_to_steps(dcd_report_time, time_step, "DCD report time")
    nvt_step_schedule = _split_steps(nvt_steps, nvt_temp_scaling_steps, "NVT temperature scaling steps")
    npt_step_schedule = _split_steps(npt_steps, npt_restraint_scaling_steps, "NPT restraint scaling steps")
except ValueError as e:
    print(f"Parameter error: {e}")
    exit(1)


def _normalize_chain_id(chain_id):
    if chain_id is None:
        return ""
    return str(chain_id).strip()


def _residue_pair_key(chain_id, residue_id):
    chain = _normalize_chain_id(chain_id)
    try:
        residue = int(str(residue_id).strip())
    except Exception as exc:
        raise ValueError(f"Invalid residue ID in restraint selection: {residue_id!r}") from exc
    return (chain, residue)


def _normalize_residue_id(residue_id):
    try:
        return int(str(residue_id).strip())
    except Exception as exc:
        raise ValueError(f"Invalid residue ID in restraint selection: {residue_id!r}") from exc


def _load_restraint_residue_pairs(json_path):
    if json_path is None:
        return None, None
    with open(json_path, "r") as handle:
        payload = json.load(handle)
    residue_pairs = None
    residue_ids = None
    if isinstance(payload, dict):
        if "residue_pairs" in payload:
            pairs = payload["residue_pairs"]
            if not isinstance(pairs, list):
                raise ValueError("'residue_pairs' must be a list.")
            residue_pairs = set()
            for entry in pairs:
                if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                    raise ValueError(f"Invalid restraint residue-pair entry: {entry!r}")
                residue_pairs.add(_residue_pair_key(entry[0], entry[1]))
        if "residue_ids" in payload:
            ids = payload["residue_ids"]
            if not isinstance(ids, list):
                raise ValueError("'residue_ids' must be a list.")
            residue_ids = {_normalize_residue_id(entry) for entry in ids}
        if residue_pairs is None and residue_ids is None:
            raise ValueError("Restraint selection JSON must contain 'residue_pairs' and/or 'residue_ids'.")
    elif isinstance(payload, list):
        residue_pairs = set()
        for entry in payload:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ValueError(f"Invalid restraint residue-pair entry: {entry!r}")
            residue_pairs.add(_residue_pair_key(entry[0], entry[1]))
    else:
        raise ValueError("Restraint selection JSON must be a list or a dict.")
    if residue_pairs is not None and not residue_pairs:
        raise ValueError("Restraint selection JSON did not contain any valid residue pairs.")
    if residue_ids is not None and not residue_ids:
        raise ValueError("Restraint selection JSON did not contain any valid residue IDs.")
    return residue_pairs, residue_ids


try:
    restraint_residue_pairs, restraint_residue_ids = _load_restraint_residue_pairs(restraint_residue_pairs_json)
except ValueError as e:
    print(f"Parameter error: {e}")
    exit(1)


def getHeavyAtoms(topology, exclude_solvent=True, residue_pairs=None, residue_ids=None):
    """Return non-hydrogen atoms, skipping water and common ions."""
    heavy_atoms = []
    ion_names = {"NA", "K", "CL", "MG", "CA", "ZN", "LI", "RB", "SR", "BA", "CU"}
    for residue in topology.residues():
        try:
            is_water = Topology.isWater(residue)
        except Exception:
            is_water = residue.name.upper() in {"HOH", "WAT", "TIP3", "SOL"}
        if exclude_solvent and is_water:
            continue
        if residue.name.upper() in ion_names:
            continue
        residue_id = getattr(residue, "id", None)
        if residue_pairs is not None or residue_ids is not None:
            chain = getattr(getattr(residue, "chain", None), "id", None)
            try:
                pair = _residue_pair_key(chain, residue_id)
            except ValueError:
                continue
            residue_number = pair[1]
            selected = False
            if residue_pairs is not None and pair in residue_pairs:
                selected = True
            if residue_ids is not None and residue_number in residue_ids:
                selected = True
            if not selected:
                continue
        for atom in residue.atoms():
            element = getattr(atom, "element", None)
            symbol = getattr(element, "symbol", None)
            if symbol == "H":
                continue
            heavy_atoms.append(atom)
    return heavy_atoms

def addHeavyAtomsPositionalRestraintForce(system, positions, topology, restraint_constant, has_box, residue_pairs=None, residue_ids=None):
    """
    Add a positional restraint force for heavy atoms.

    Parameters:
    system (System): The OpenMM system.
    positions (list): The positions of the atoms.
    topology (Topology): The topology of the system.
    restraint_constant (float): The force constant for the restraints.
    has_box (bool): True when periodic conditions are present.

    Returns:
    CustomExternalForce: The positional restraint force.
    """
    heavy_atoms = getHeavyAtoms(topology, residue_pairs=residue_pairs, residue_ids=residue_ids)
    dist_expr = "periodicdistance(x, y, z, x0, y0, z0)" if has_box else "sqrt((x-x0)^2 + (y-y0)^2 + (z-z0)^2)"
    posres_force = omm.CustomExternalForce(f"k*{dist_expr}^2")
    force_constant = (
        restraint_constant * u.kilocalories_per_mole / u.angstroms**2
    ).value_in_unit(u.kilojoules_per_mole / u.nanometer**2)
    posres_force.addGlobalParameter("k", force_constant)
    posres_force.addPerParticleParameter("x0")
    posres_force.addPerParticleParameter("y0")
    posres_force.addPerParticleParameter("z0")

    if not heavy_atoms:
        raise ValueError("No heavy atoms matched the requested positional-restraint selection.")

    for atom in heavy_atoms:
        posres_force.addParticle(atom.index, positions[atom.index].value_in_unit(u.nanometers))

    system.addForce(posres_force)
    return posres_force

def removeHeavyAtomPositionalRestraintForce(system):
    """
    Remove the positional restraint force for heavy atoms.

    Parameters:
    system (System): The OpenMM system.
    """
    for i, force in enumerate(system.getForces()):
        if isinstance(force, omm.CustomExternalForce) and 'k' in [force.getGlobalParameterName(j) for j in range(force.getNumGlobalParameters())]:
            system.removeForce(i)
            break


def addProteinCOMFloorRestraint(system, positions, topology, floor_axis, floor_k, partner_residue_names):
    """
    Add a flat-bottom restraint that prevents the protein COM from crossing the
    midplane between its initial position and the partner (slab) along floor_axis.

    The floor coordinate is determined automatically: it is set to the midpoint
    between the initial protein COM and the partner-atom centroid along the
    specified Cartesian axis.  The restraint fires only when the protein COM
    moves past this midpoint toward the partner, blocking PBC-mediated face-
    crossing artefacts without biasing the bound-state ensemble.

    Parameters:
    system (System): The OpenMM system.
    positions: Initial atom positions (OpenMM Quantity with length units).
    topology (Topology): The system topology.
    floor_axis (int): Cartesian axis to restrain (0=x, 1=y, 2=z).
    floor_k (float): Force constant in kcal/mol/Å².
    partner_residue_names (list[str]): Residue names belonging to the partner
        (slab) molecule, e.g. ["ROH", "4GB", "0GB"].
    """
    kcal_to_kj = 4.184
    ang_to_nm = 0.1
    ion_names = {"NA", "K", "CL", "MG", "CA", "ZN", "LI", "RB", "SR", "BA", "CU"}
    partner_upper = {n.upper() for n in partner_residue_names}

    partner_indices = []
    protein_indices = []
    for residue in topology.residues():
        try:
            is_water = Topology.isWater(residue)
        except Exception:
            is_water = residue.name.upper() in {"HOH", "WAT", "TIP3", "SOL"}
        if is_water:
            continue
        if residue.name.upper() in ion_names:
            continue
        is_partner = residue.name.upper() in partner_upper
        for atom in residue.atoms():
            element = getattr(atom, "element", None)
            symbol = getattr(element, "symbol", None)
            if symbol == "H":
                continue
            if is_partner:
                partner_indices.append(atom.index)
            else:
                protein_indices.append(atom.index)

    if not protein_indices:
        raise ValueError(
            "Protein COM floor restraint: no protein heavy atoms found. "
            "Check --protein_floor_partner_residue_names."
        )
    if not partner_indices:
        raise ValueError(
            "Protein COM floor restraint: no partner heavy atoms found. "
            "Check --protein_floor_partner_residue_names."
        )

    pos_nm = positions.value_in_unit(u.nanometers)
    protein_com = sum(pos_nm[i][floor_axis] for i in protein_indices) / len(protein_indices)
    partner_com = sum(pos_nm[i][floor_axis] for i in partner_indices) / len(partner_indices)
    floor_coord_nm = (protein_com + partner_com) / 2.0

    axis_label = ("x1", "y1", "z1")[floor_axis]
    if protein_com >= partner_com:
        # Protein is on the positive side; penalise if it drops below the floor.
        energy_expr = f"k_floor * max(0, floor_coord - {axis_label})^2"
    else:
        # Protein is on the negative side; penalise if it rises above the floor.
        energy_expr = f"k_floor * max(0, {axis_label} - floor_coord)^2"

    k_floor_kj = floor_k * kcal_to_kj / (ang_to_nm ** 2)
    floor_force = omm.CustomCentroidBondForce(1, energy_expr)
    floor_force.addPerBondParameter("k_floor")
    floor_force.addPerBondParameter("floor_coord")
    floor_force.addGroup(protein_indices)
    floor_force.addBond([0], [k_floor_kj, floor_coord_nm])
    system.addForce(floor_force)

    print(
        f"Protein COM floor restraint: axis={'xyz'[floor_axis]}, "
        f"protein_com={protein_com * 10:.2f} Å, partner_com={partner_com * 10:.2f} Å, "
        f"floor={floor_coord_nm * 10:.2f} Å, k={floor_k:.1f} kcal/mol/Å²"
    )
    return floor_force


class CustomDataReporter(StateDataReporter):
    """
    Data reporter to report custom data.

    Parameters:
    system (System): The OpenMM system.
    file (str): The file to write the report.
    reportInterval (int): The interval (in steps) at which to report data.
    """
    def __init__(self, system, file, reportInterval, **kwargs):
        super(CustomDataReporter, self).__init__(file, reportInterval, **kwargs)
        self.system = system
        self.force_groups = self.setForceGroups()

    def setForceGroups(self):
        """
        Set force groups for energy reporting.

        Returns:
        dict: A dictionary mapping force names to force group indices.
        """
        force_groups = {}
        for i, force in enumerate(self.system.getForces()):
            force_name = type(force).__name__
            if force_name == 'CustomExternalForce':
                force_name = 'PositionalRestraintForce'
            elif force_name == 'MonteCarloBarostat':
                continue
            elif force_name == 'CMMotionRemover':
                continue  # Skip adding CMMotionRemover to force groups for energy reporting
            force_groups[force_name] = i + 1
            force.setForceGroup(i + 1)
        return force_groups

    def _constructHeaders(self):
        """
        Construct headers for the report file.

        Returns:
        list: A list of headers.
        """
        headers = super()._constructHeaders()
        for force in self.force_groups:
            headers.append(f'{force} [kcal/mol]')
        return headers

    def _constructReportValues(self, simulation, state):
        """
        Construct report values.

        Parameters:
        simulation (Simulation): The OpenMM simulation.
        state (State): The current state of the simulation.

        Returns:
        list: A list of report values.
        """
        values = super()._constructReportValues(simulation, state)
        for force in self.force_groups:
            group = self.force_groups[force]
            energy = simulation.context.getState(getEnergy=True, groups={group}).getPotentialEnergy().value_in_unit(u.kilocalories_per_mole)
            values.append(energy)
        return values

def _chunk_number_from_filename(filename):
    match = re.match(r'^production_(\d+)\.data$', filename)
    if not match:
        return None
    return int(match.group(1))

def get_last_step_from_report():
    """
    Get the last step from the production data report file.

    Returns:
    tuple: The last step and the last chunk file.
    """
    last_step = 0
    last_chunk_file = None
    last_chunk_number = None
    for filename in os.listdir('.'):
        if not (filename.startswith('production_') and filename.endswith('.data')):
            continue
        chunk_number = _chunk_number_from_filename(filename)
        if chunk_number is None:
            continue
        if last_chunk_number is None or chunk_number > last_chunk_number:
            last_chunk_number = chunk_number
            last_chunk_file = filename

    if last_chunk_file:
        with open(last_chunk_file, 'r') as f:
            for line in f:
                if line.startswith("#"):
                    continue
                last_step = int(line.split(',')[0])

    return last_step, last_chunk_file

def calculate_zfill(num_chunks):
    """
    Calculate the zero-fill length based on the number of chunks.

    Parameters:
    num_chunks (int): The number of chunks.

    Returns:
    int: The zero-fill length.
    """
    return max(2, len(str(num_chunks)))

def check_rename_needed(zfill_length):
    """
    Check if renaming of chunk files is needed based on the zero-fill length.

    Parameters:
    zfill_length (int): The zero-fill length.

    Returns:
    bool: True if renaming is needed, False otherwise.
    """
    for filename in os.listdir('.'):
        if filename.startswith('production_') and (filename.endswith('.data') or filename.endswith('.dcd') or filename.endswith('.chk')):
            parts = filename.split('_')
            chunk_num = parts[1].split('.')[0]
            if len(chunk_num) != zfill_length:
                return True
    return False

def rename_chunk_files(zfill_length):
    """
    Rename chunk files to match the zero-fill length.

    Parameters:
    zfill_length (int): The zero-fill length.
    """
    for filename in os.listdir('.'):
        if filename.startswith('production_') and (filename.endswith('.data') or filename.endswith('.dcd') or filename.endswith('.chk')):
            parts = filename.split('_')
            chunk_num = parts[1].split('.')[0]
            new_chunk_num = chunk_num.zfill(zfill_length)
            new_filename = filename.replace(chunk_num, new_chunk_num)
            os.rename(filename, new_filename)

def _chunk_index_from_report_file(report_file):
    if not report_file:
        return None
    chunk_number = _chunk_number_from_filename(report_file)
    if chunk_number is None:
        return None
    return chunk_number - 1

def _get_checkpoint_step(simulation):
    try:
        state = simulation.context.getState(getStep=True)
    except Exception:
        return None
    try:
        return int(state.getStepCount())
    except Exception:
        return None

def _has_barostat(system):
    return any(isinstance(force, omm.MonteCarloBarostat) for force in system.getForces())

def _add_production_barostat(system, temperature_kelvin):
    """Add the 1 bar Monte Carlo barostat used from NPT equilibration onwards.

    Production runs at constant pressure. The barostat is a Force of the System and is
    not stored in a checkpoint, so a resumed run must add it again before continuing;
    otherwise the continuation silently runs at constant volume.
    Returns True if a barostat was added, False if one was already present.
    """
    if _has_barostat(system):
        return False
    system.addForce(omm.MonteCarloBarostat(1 * u.bar, temperature_kelvin * u.kelvin))
    return True

# Define function to get the current time
def current_time():
    return time.time()

# Define function to print elapsed time
def print_elapsed_time(start, end, description):
    elapsed = end - start
    print(f"{description} took {elapsed:.2f} seconds.")

# Define function to compute ns/day
def compute_ns_per_day(simulation_time_ns, elapsed_seconds):
    return (simulation_time_ns / elapsed_seconds) * 86400

# Main simulation script
try:
    # Load the input files
    if input_format == 'amber':
        topology_source = AmberPrmtopFile(input_topology_path)
        coordinate_source = AmberInpcrdFile(input_coordinate_path)
        system_topology = topology_source.topology
        initial_positions = coordinate_source.positions
        initial_box_vectors = coordinate_source.boxVectors
        topology_label = 'prmtop file'
        coordinate_label = 'inpcrd file'
    elif input_format == 'charmm':
        topology_source = CharmmPsfFile(input_topology_path)
        coordinate_source = CharmmCrdFile(input_coordinate_path)
        if charmm_sysinfo:
            _apply_charmm_box(topology_source, charmm_sysinfo)
        charmm_params = _load_charmm_parameter_set(charmm_toppar)
        system_topology = topology_source.topology
        initial_positions = coordinate_source.positions
        initial_box_vectors = system_topology.getPeriodicBoxVectors()
        topology_label = 'psf file'
        coordinate_label = 'crd file'
    else:
        raise ValueError(f"Unsupported input format: {input_format}")

    # Create system from the given input files
    print('Initializing system from input files:')
    print(f'\tinput format: {input_format}')
    print(f'\t{topology_label}: {input_topology_path}')
    print(f'\t{coordinate_label}: {input_coordinate_path}')
    if input_format == 'charmm':
        print(f'\ttoppar file: {charmm_toppar}')
        if charmm_sysinfo:
            print(f'\tsysinfo file: {charmm_sysinfo}')

    # --- detect periodicity and atom count
    has_box = (initial_box_vectors is not None) or (system_topology.getUnitCellDimensions() is not None)
    n_atoms = system_topology.getNumAtoms()
    print(f"System atoms: {n_atoms}")
    print(f"Periodic box present?: {has_box}")

    # --- choose nonbonded method based on periodicity
    nb_method = PME if has_box else NoCutoff
    nb_cutoff = 1 * u.nanometer if has_box else None

    system_kwargs = dict(nonbondedMethod=nb_method, constraints=HBonds, rigidWater=True)
    if nb_cutoff is not None:
        system_kwargs["nonbondedCutoff"] = nb_cutoff
    if has_box:
        system_kwargs["ewaldErrorTolerance"] = 1e-4
    if input_format == 'amber':
        system = topology_source.createSystem(**system_kwargs)
    else:
        system = topology_source.createSystem(charmm_params, **system_kwargs)
    # Remove center-of-mass drift every 100 steps
    system.addForce(omm.CMMotionRemover(100))

    # Persistent flat-bottom COM floor restraint (blocks PBC face-crossing artefacts)
    if protein_floor_axis is not None:
        if not protein_floor_partner_residue_names:
            raise ValueError(
                "--protein_floor_partner_residue_names is required when "
                "--protein_floor_axis is set."
            )
        addProteinCOMFloorRestraint(
            system, initial_positions, system_topology,
            protein_floor_axis, protein_floor_k,
            protein_floor_partner_residue_names,
        )

    # Set up integrator
    integrator = omm.LangevinMiddleIntegrator(temperature * u.kelvin, collision_rate / u.picosecond, time_step * u.picoseconds)
    if seed is not None:
        integrator.setRandomNumberSeed(seed)

    # Persist serialized system/integrator for reproducibility
    with open('system.xml', 'w') as f:
        f.write(omm.XmlSerializer.serialize(system))
    with open('integrator.xml', 'w') as f:
        f.write(omm.XmlSerializer.serialize(integrator))

    if platform_name:
        platform = omm.Platform.getPlatformByName(platform_name)
        if platform_properties:
            simulation = Simulation(system_topology, system, integrator, platform, platform_properties)
        else:
            simulation = Simulation(system_topology, system, integrator, platform)
        print(f"Using OpenMM platform: {platform_name}")
        if platform_properties:
            print(f"Platform properties: {platform_properties}")
    else:
        simulation = Simulation(system_topology, system, integrator)

    # Initialize simulation
    simulation.context.setPositions(initial_positions)
    # Ensure periodic box vectors are present when using PME
    if initial_box_vectors is not None:
        simulation.context.setPeriodicBoxVectors(*initial_box_vectors)
    if not platform_name:
        print(f"Using OpenMM platform: {simulation.context.getPlatform().getName()}")

    checkpoint_file = 'production.chk'

    # Calculate chunking information
    num_chunks = total_steps // chunk_steps
    remaining_steps = total_steps % chunk_steps

    if remaining_steps > 0:
        num_chunks += 1

    # Calculate zfill length and check if renaming is needed
    zfill_length = calculate_zfill(num_chunks)
    if check_rename_needed(zfill_length):
        rename_chunk_files(zfill_length)

    last_report_step, last_report_file = get_last_step_from_report()
    last_report_step = _to_production_steps(last_report_step, equilibration_steps)
    last_report_chunk = _chunk_index_from_report_file(last_report_file)
    if last_report_chunk is None and last_report_step > 0:
        last_report_chunk = last_report_step // chunk_steps
    if last_report_chunk is not None and last_report_step > 0:
        report_chunk_start = last_report_chunk * chunk_steps
        if last_report_step < report_chunk_start:
            last_report_step = report_chunk_start + last_report_step

    checkpoint_loaded = False
    checkpoint_path = None
    checkpoint_label = None
    loaded_chunk_index = None

    if last_report_chunk is not None:
        chunk_suffix = str(last_report_chunk + 1).zfill(zfill_length)
        chunk_checkpoint_file = f'production_{chunk_suffix}.chk'
        if os.path.exists(chunk_checkpoint_file):
            checkpoint_path = chunk_checkpoint_file
            checkpoint_label = "Chunk"
            loaded_chunk_index = last_report_chunk
        elif os.path.exists(checkpoint_file):
            checkpoint_path = checkpoint_file
            checkpoint_label = "General"
    elif os.path.exists(checkpoint_file):
        checkpoint_path = checkpoint_file
        checkpoint_label = "General"

    if checkpoint_path:
        print(f"{checkpoint_label} checkpoint file {checkpoint_path} found. Loading checkpoint.")
        simulation.loadCheckpoint(checkpoint_path)
        checkpoint_loaded = True

    if not checkpoint_loaded:
        # Check for the latest chunk checkpoint file if no prior checkpoint was chosen
        for chunk in range(num_chunks - 1, -1, -1):
            chunk_suffix = str(chunk + 1).zfill(zfill_length)
            chunk_checkpoint_file = f'production_{chunk_suffix}.chk'
            if os.path.exists(chunk_checkpoint_file):
                print(f'Chunk checkpoint file {chunk_checkpoint_file} found. Loading checkpoint.')
                simulation.loadCheckpoint(chunk_checkpoint_file)
                checkpoint_loaded = True
                checkpoint_path = chunk_checkpoint_file
                last_report_chunk = chunk
                loaded_chunk_index = chunk
                break

    if checkpoint_loaded:
        checkpoint_step = _get_checkpoint_step(simulation)
        checkpoint_step = _to_production_steps(checkpoint_step, equilibration_steps)
        last_step = 0
        if checkpoint_path == checkpoint_file:
            if last_report_chunk is not None:
                checkpoint_chunk_start = last_report_chunk * chunk_steps
                checkpoint_chunk_end = min(checkpoint_chunk_start + chunk_steps, total_steps)
                if last_report_step >= checkpoint_chunk_end:
                    last_step = checkpoint_chunk_end
                elif last_report_step > 0:
                    last_step = checkpoint_chunk_start
                else:
                    last_step = checkpoint_chunk_start
            elif checkpoint_step is not None and checkpoint_step > 0:
                last_step = checkpoint_step
        else:
            if last_report_step > 0:
                last_step = last_report_step
            elif checkpoint_step is not None and checkpoint_step > 0:
                if loaded_chunk_index is not None:
                    checkpoint_chunk_start = loaded_chunk_index * chunk_steps
                    if checkpoint_step < checkpoint_chunk_start:
                        checkpoint_step = checkpoint_chunk_start + checkpoint_step
                last_step = checkpoint_step
            elif loaded_chunk_index is not None:
                last_step = loaded_chunk_index * chunk_steps
            elif last_report_chunk is not None:
                last_step = last_report_chunk * chunk_steps

        # Check if the simulation has finished
        if last_step >= total_steps:
            print(f'Simulation has already run for {simulation_time}ns, increase the simulation time to continue...')
            exit()

        # Determine the correct chunk to start from
        chunk = last_step // chunk_steps

        # A checkpoint does not carry the barostat: restore constant-pressure production.
        if has_box:
            if _add_production_barostat(system, temperature):
                simulation.context.reinitialize(preserveState=True)
            print(f'\tResuming production at constant pressure (1 bar, {temperature} K): barostat restored.')
    else:
        print('\tAdding positional restraint force')
        # Add a restraint force to the system
        posres_force = addHeavyAtomsPositionalRestraintForce(
            system,
            initial_positions,
            system_topology,
            restraint_constant,
            has_box,
            residue_pairs=restraint_residue_pairs,
            residue_ids=restraint_residue_ids,
        )

        # Set up equilibration reporters
        equilibration_reporter = CustomDataReporter(system, 'equilibration.data', equilibration_data_report_steps, step=True,
                                                    potentialEnergy=True, temperature=True)
        if equilibration_dcd_report_steps:
            equilibration_dcd_reporter = DCDReporter('equilibration.dcd', equilibration_dcd_report_steps)
            simulation.reporters.append(equilibration_dcd_reporter)
        simulation.reporters.append(equilibration_reporter)
        simulation.context.reinitialize(preserveState=True)

        # Setup and run energy minimization
        print('Applying energy minimization.')
        minimization_start = current_time()
        simulation.minimizeEnergy()
        print('\tDone')
        minimization_end = current_time()
        print_elapsed_time(minimization_start, minimization_end, "Energy minimization")
        # Store minimized structure
        print('\tStoring minimized structure')
        with open('minimized.pdb', 'w') as of:
            state = simulation.context.getState(getPositions=True)
            positions = state.getPositions()
            PDBFile.writeFile(system_topology, positions, of)

        # Store energy of the minimized state (step 0)
        state = simulation.context.getState(getEnergy=True)
        equilibration_reporter.report(simulation, state)

        # Run NVT equilibration
        initial_temperature = 5 * u.kelvin
        simulation.context.setVelocitiesToTemperature(initial_temperature)
        nvt_simulation_steps = nvt_steps
        nvt_simulation_time = nvt_simulation_steps * time_step

        print('NVT equilibration:')
        print(f'\tThe simulation will run for {nvt_simulation_steps} steps with a time step of {time_step} ps ({nvt_simulation_time} ps).')

        nvt_start = current_time()
        T_initial = 5.0
        T_final = temperature
        if nvt_temp_scaling_steps == 1:
            temperature_schedule = [T_final * u.kelvin]
        else:
            dT = (T_final - T_initial) / (nvt_temp_scaling_steps - 1)
            temperature_schedule = [(T_initial + i * dT) * u.kelvin for i in range(nvt_temp_scaling_steps)]
        for i, (segment_steps, current_temperature) in enumerate(zip(nvt_step_schedule, temperature_schedule)):
            integrator.setTemperature(current_temperature)
            print(f'\r{" " * 80}', end='\r')
            print(f'\tRunning NVT temperature scaling step {i+1} of {nvt_temp_scaling_steps} at T={current_temperature}', end='\r')
            simulation.step(segment_steps)

        print(f'\r{" " * 80}', end='\r')
        print('\tFinished running NVT equilibration.')
        nvt_end = current_time()
        nvt_elapsed = nvt_end - nvt_start
        ns_per_day = compute_ns_per_day(nvt_time, nvt_elapsed)
        print_elapsed_time(nvt_start, nvt_end, "NVT equilibration")
        print(f"NVT equilibration performance: {ns_per_day:.2f} ns/day")

        # Run NPT equilibration
        npt_simulation_steps = npt_steps
        npt_simulation_time = npt_simulation_steps * time_step

        print('NPT equilibration')
        print('\tInitializing Monte Carlo Barostat:')
        print(f'\tTemperature: {temperature} K')
        print(f'\tPressure: 1 bar')
        _add_production_barostat(system, temperature)
        simulation.context.reinitialize(preserveState=True)
        simulation.context.setVelocitiesToTemperature(temperature * u.kelvin)

        print(f'\tThe simulation will run for {npt_simulation_steps} steps with a time step of {time_step} ps ({npt_simulation_time / 1000} ns).')
        initial_restraint_constant = restraint_constant
        denom = max(npt_restraint_scaling_steps - 1, 1)
        npt_start = current_time()
        for i, segment_steps in enumerate(npt_step_schedule):
            t = i / denom
            K = (
                initial_restraint_constant * (1 - t)**4 * u.kilocalories_per_mole / u.angstroms**2
            ).value_in_unit(u.kilojoules_per_mole / u.nanometer**2)
            posres_force.setGlobalParameterDefaultValue(0, K)
            simulation.context.setParameter('k', K)
            print(f'\r{" " * 100}', end='\r')
            print(f'\tRunning NPT restraint scaling step {i+1} of {npt_restraint_scaling_steps} at a restraint constant of {K}', end='\r')
            simulation.step(segment_steps)
        print(f'\r{" " * 100}', end='\r')
        print('\tFinished running NPT equilibration.')
        npt_end = current_time()
        npt_elapsed = npt_end - npt_start
        ns_per_day = compute_ns_per_day(npt_time, npt_elapsed)
        print_elapsed_time(npt_start, npt_end, "NPT equilibration")
        print(f"NPT equilibration performance: {ns_per_day:.2f} ns/day")

        # Remove positional restraint force
        print('Production Run')
        print('\tRemoving positional restraint force')
        removeHeavyAtomPositionalRestraintForce(system)
        simulation.context.reinitialize(preserveState=True)

        last_step = 0  # No steps completed in production run
        chunk = 0

    resume_step = last_step
    resume_report_step = last_report_step
    resume_from_report = resume_step == resume_report_step and resume_step > 0

    # Run the production simulation in chunks
    for chunk in range(chunk, num_chunks):
        chunk_start_step = chunk * chunk_steps
        chunk_end_step = min(chunk_start_step + chunk_steps, total_steps)
        chunk_suffix = str(chunk + 1).zfill(zfill_length)

        if last_step > chunk_start_step:
            print(f"Resuming from step {last_step}.")

        steps_to_run = chunk_end_step - max(last_step, chunk_start_step)
        if steps_to_run <= 0:
            print('\tChunk already complete; skipping.')
            continue

        data_file = f'production_{chunk_suffix}.data'
        dcd_file = f'production_{chunk_suffix}.dcd'
        data_file_exists = os.path.isfile(data_file)
        dcd_file_exists = os.path.isfile(dcd_file)
        append_data = data_file_exists and resume_from_report and (chunk_start_step < resume_step <= chunk_end_step)
        append_dcd = dcd_file_exists and append_data

        try:
            production_reporter = CustomDataReporter(system, data_file, production_data_report_steps, step=True,
                                                     potentialEnergy=True, temperature=True, append=append_data)
        except TypeError:
            data_mode = 'a' if append_data else 'w'
            production_reporter = CustomDataReporter(system, open(data_file, data_mode), production_data_report_steps,
                                                     step=True, potentialEnergy=True, temperature=True)
        production_dcd_reporter = DCDReporter(dcd_file, production_dcd_report_steps, append=append_dcd)
        production_chk_reporter = CheckpointReporter(f'production_{chunk_suffix}.chk', production_data_report_steps)

        simulation.reporters = [production_reporter, production_dcd_reporter, production_chk_reporter]
        simulation.context.reinitialize(preserveState=True)

        print(f'Running production chunk {chunk_suffix} from step {chunk_start_step} to {chunk_end_step}')
        chunk_start_time = current_time()

        simulation.step(steps_to_run)
        last_step = chunk_end_step

        # Save the general checkpoint file
        simulation.saveCheckpoint(checkpoint_file)

        chunk_end_time = current_time()
        chunk_elapsed = chunk_end_time - chunk_start_time
        actual_ns = steps_to_run * time_step / 1000.0
        ns_per_day = compute_ns_per_day(actual_ns, chunk_elapsed)
        print_elapsed_time(chunk_start_time, chunk_end_time, f"Production chunk {chunk_suffix}")
        print(f"Production chunk {chunk_suffix} performance: {ns_per_day:.2f} ns/day")

    print('Production run completed.')

    # Save the final state of the system
    state = simulation.context.getState(getPositions=True, getVelocities=True)
    with open('final_state.pdb', 'w') as f:
        PDBFile.writeFile(simulation.topology, state.getPositions(), f)
    with open('final_state.xml', 'w') as f:
        f.write(omm.XmlSerializer.serialize(state))

except Exception as e:
    print(f"An error occurred: {e}")
    traceback.print_exc()
    sys.exit(1)
