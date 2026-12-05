"""Restart behaviour of scripts/md/openmm/openmm_simulation.py.

Production runs at constant pressure. These tests run the real script on a small
solvated dipeptide (CPU platform) and check that a resumed run

* still has pressure control (the box volume keeps changing), and
* writes exactly the expected frames, with no missing or repeated steps.

Requires openmm and tleap (AmberTools). Runnable with pytest or directly:
    python tests/test_openmm_simulation_restart.py
"""
import math
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'prepare_proteins',
                      'scripts', 'md', 'openmm', 'openmm_simulation.py')

TIME_STEP_PS = 0.002
REPORT_PS = 0.2            # 100 steps
CHUNK_NS = 0.002           # 1000 steps -> 10 frames per chunk
EQUIL_NS = 0.001           # 500 steps NVT + 500 steps NPT
REPORT_STEPS = int(round(REPORT_PS / TIME_STEP_PS))
CHUNK_STEPS = int(round(CHUNK_NS * 1000 / TIME_STEP_PS))
EQUIL_STEPS = 2 * int(round(EQUIL_NS * 1000 / TIME_STEP_PS))
FRAMES_PER_CHUNK = CHUNK_STEPS // REPORT_STEPS


def _have_requirements():
    try:
        import openmm  # noqa: F401
    except Exception:
        return False
    return shutil.which('tleap') is not None


def _build_system(folder):
    leap = """source leaprc.protein.ff14SB
source leaprc.water.tip3p
m = sequence { ACE ALA NME }
solvateBox m TIP3PBOX 9.0
saveamberparm m sys.prmtop sys.inpcrd
quit
"""
    with open(os.path.join(folder, 'leap.in'), 'w') as handle:
        handle.write(leap)
    subprocess.run(['tleap', '-f', 'leap.in'], cwd=folder, check=True, stdout=subprocess.DEVNULL)
    assert os.path.isfile(os.path.join(folder, 'sys.prmtop'))


def _command(simulation_ns):
    return [sys.executable, SCRIPT, 'sys.prmtop', 'sys.inpcrd', str(simulation_ns),
            '--chunk_size', str(CHUNK_NS), '--time_step', str(TIME_STEP_PS),
            '--dcd_report_time', str(REPORT_PS), '--data_report_time', str(REPORT_PS),
            '--nvt_time', str(EQUIL_NS), '--npt_time', str(EQUIL_NS),
            '--nvt_temp_scaling_steps', '5', '--npt_restraint_scaling_steps', '5',
            '--equilibration_data_report_time', '0.2', '--seed', '7',
            '--platform-name', 'CPU', '--platform-property', 'Threads=2']


def _run(folder, simulation_ns):
    result = subprocess.run(_command(simulation_ns), cwd=folder, capture_output=True, text=True)
    return result


def _dcd_volumes(path):
    """Unit-cell volume of every frame, read from the DCD frame headers."""
    volumes = []
    with open(path, 'rb') as handle:
        assert struct.unpack('i', handle.read(4))[0] == 84
        header = handle.read(84)
        assert header[:4] == b'CORD'
        has_cell = struct.unpack('20i', header[4:])[10]
        assert has_cell
        handle.read(4)
        title = struct.unpack('i', handle.read(4))[0]
        handle.read(title)
        handle.read(4)
        handle.read(4)
        natom = struct.unpack('i', handle.read(4))[0]
        handle.read(4)
        start = handle.tell()
        frame_bytes = 56 + 3 * (4 * natom + 8)
        payload = os.path.getsize(path) - start
        assert payload % frame_bytes == 0, 'truncated DCD frame'
        for index in range(payload // frame_bytes):
            handle.seek(start + index * frame_bytes + 4)
            a, gamma, b, beta, alpha, c = struct.unpack('6d', handle.read(48))

            def cosine(value):
                return value if abs(value) <= 1 else math.cos(math.radians(value))

            ca, cb, cg = cosine(alpha), cosine(beta), cosine(gamma)
            volumes.append(a * b * c * math.sqrt(1 - ca * ca - cb * cb - cg * cg + 2 * ca * cb * cg))
    return volumes


def _data_steps(path):
    with open(path) as handle:
        return [int(line.split(',')[0]) for line in handle if line.strip() and not line.startswith('#')]


def _expected_steps(chunk_number):
    first = EQUIL_STEPS + (chunk_number - 1) * CHUNK_STEPS + REPORT_STEPS
    return list(range(first, first + CHUNK_STEPS, REPORT_STEPS))


def _check_chunk(folder, chunk_number, label):
    name = f'production_{chunk_number:02d}'
    steps = _data_steps(os.path.join(folder, name + '.data'))
    assert steps == _expected_steps(chunk_number), f'{label}: {name}.data steps {steps}'
    volumes = _dcd_volumes(os.path.join(folder, name + '.dcd'))
    assert len(volumes) == FRAMES_PER_CHUNK, f'{label}: {name}.dcd has {len(volumes)} frames'
    return volumes


def _assert_pressure_control(volumes, label):
    distinct = len(set(volumes))
    assert distinct >= 3, f'{label}: box volume takes only {distinct} value(s); barostat inactive'


def test_resume_after_completed_chunk_keeps_barostat_and_frames():
    if not _have_requirements():
        return
    folder = tempfile.mkdtemp(prefix='omm_restart_')
    try:
        _build_system(folder)
        first = _run(folder, CHUNK_NS)
        assert first.returncode == 0, first.stdout[-2000:] + first.stderr[-2000:]
        _assert_pressure_control(_check_chunk(folder, 1, 'fresh'), 'fresh chunk 1')

        second = _run(folder, 3 * CHUNK_NS)
        assert second.returncode == 0, second.stdout[-2000:] + second.stderr[-2000:]
        assert 'barostat restored' in second.stdout
        _check_chunk(folder, 1, 'after resume')
        for chunk_number in (2, 3):
            _assert_pressure_control(_check_chunk(folder, chunk_number, 'resumed'), f'resumed chunk {chunk_number}')
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def test_resume_after_kill_inside_chunk_keeps_barostat_and_frames():
    if not _have_requirements():
        return
    folder = tempfile.mkdtemp(prefix='omm_restart_kill_')
    try:
        _build_system(folder)
        process = subprocess.Popen(_command(2 * CHUNK_NS), cwd=folder, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL)
        data_file = os.path.join(folder, 'production_02.data')
        deadline = time.time() + 600
        killed = False
        while time.time() < deadline and process.poll() is None:
            if os.path.isfile(data_file) and 3 <= len(_data_steps(data_file)) <= 7:
                process.send_signal(signal.SIGKILL)
                process.wait()
                killed = True
                break
            time.sleep(0.02)
        if process.poll() is None:
            process.kill()
        assert killed, 'could not interrupt the run inside chunk 2'

        resumed = _run(folder, 2 * CHUNK_NS)
        assert resumed.returncode == 0, resumed.stdout[-2000:] + resumed.stderr[-2000:]
        assert 'barostat restored' in resumed.stdout
        _check_chunk(folder, 1, 'after kill')
        _assert_pressure_control(_check_chunk(folder, 2, 'killed and resumed'), 'resumed chunk 2')
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def test_failure_exits_non_zero():
    if not _have_requirements():
        return
    folder = tempfile.mkdtemp(prefix='omm_restart_fail_')
    try:
        _build_system(folder)
        with open(os.path.join(folder, 'sys.inpcrd'), 'w') as handle:
            handle.write('not a coordinate file\n')
        result = _run(folder, CHUNK_NS)
        assert result.returncode != 0, 'a failed run must not exit with status 0'
    finally:
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == '__main__':
    if not _have_requirements():
        print('SKIPPED: openmm or tleap not available')
        sys.exit(0)
    failures = 0
    for name, function in sorted(globals().items()):
        if name.startswith('test_') and callable(function):
            try:
                function()
                print('PASS', name)
            except AssertionError as error:
                failures += 1
                print('FAIL', name, '::', str(error)[:1500])
    sys.exit(1 if failures else 0)
