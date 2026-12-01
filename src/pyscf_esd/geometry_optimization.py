"""Optional internal-coordinate optimization and geometry restart records."""

from __future__ import annotations

from dataclasses import asdict
from importlib.util import find_spec
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np

from ._output import report_progress
from .cpu import ElectronicConvergenceError


_AUTO_MIN_ATOMS = 8
_GEOMETRIC_OPTIONS = dict(
    maxiter=120, convergence_energy=1e-9,
    convergence_grms=5e-6, convergence_gmax=8e-6,
    convergence_drms=1e-4, convergence_dmax=2e-4,
)
_GEOMETRIC_EXCITED_TRUST = dict(trust=0.06, tmax=0.10)
_GEOMETRIC_TRIAL_CACHE_SIZE = 4


def select_optimizer(requested, coordinates, *, available=None):
    if requested not in ("auto", "cartesian", "geometric"):
        raise ValueError("optimizer must be auto, cartesian or geometric")
    if requested == "cartesian":
        return "cartesian", "requested"
    if requested == "auto":
        if len(coordinates) < _AUTO_MIN_ATOMS:
            return "cartesian", "fewer_than_eight_atoms"
        _, lengths, _ = np.linalg.svd(coordinates - coordinates.mean(axis=0), full_matrices=False)
        if lengths[1] <= 0.01 * lengths[0]:
            return "cartesian", "linear_or_nearly_linear_input"
    if available is None:
        available = find_spec("geometric") is not None
    if not available:
        if requested == "geometric":
            raise ValueError("optimizer='geometric' requires the optional geometric package")
        return "cartesian", "geometric_unavailable"
    return "geometric", "requested" if requested == "geometric" else "nonlinear_polyatomic_input"


def optimize_geometric(evaluate, initial, gradient, state, *, stationary_tolerance, save=None):
    """Drive geomeTRIC via the same analytic energies and gradients as Cartesian BFGS."""
    from geometric.engine import Engine
    from geometric.errors import GeomOptNotConvergedError, GeomOptStructureError
    from geometric.internal import DelocalizedInternalCoordinates
    from geometric.molecule import Molecule
    from geometric.nifty import ang2bohr, bohr2ang
    from geometric.optimize import Optimize
    from geometric.params import OptParams

    molecule = Molecule()
    native_mol = initial.seed.mol if state == "S0" else initial.point.mol
    molecule.elem = [native_mol.atom_pure_symbol(i) for i in range(native_mol.natm)]
    molecule.xyzs = [initial.coordinates * bohr2ang]
    molecule.build_topology()
    label = "S0" if state == "S0" else "Tracked singlet"

    class AnalyticEngine(Engine):
        def __init__(self):
            super().__init__(molecule)
            self.accepted = self.pending = initial
            self.evaluations = 0
            self.cache_hits = 0

        def calc(self, coords, dirname, read_data=False, copydir=None):
            coordinates = coords.reshape(-1, 3)
            key = coordinates.tobytes()
            at_anchor = np.array_equal(coordinates, self.accepted.coordinates)
            cached = self.stored_calcs.get(key)
            point = self.accepted if at_anchor else cached
            new_trial = point is None
            if new_trial:
                point = evaluate(coordinates.copy(), self.accepted)
            force = gradient(point)
            if new_trial:
                self.stored_calcs[key] = point
                if len(self.stored_calcs) > _GEOMETRIC_TRIAL_CACHE_SIZE:
                    self.stored_calcs.popitem(last=False)
                self.evaluations += 1
                maximum_gradient = np.linalg.norm(force, axis=1).max()
                report_progress(
                    f"{label} geomeTRIC trial {self.evaluations:3d}  |  E {point.energy: .10f} Eh  |  "
                    f"max |∇E| {maximum_gradient:.2e} Eh/bohr", level=2,
                )
            elif not at_anchor:
                self.stored_calcs.move_to_end(key)
                self.cache_hits += 1
            self.pending = point
            return {"energy": point.energy, "gradient": force.ravel().copy()}

        def save_guess_files(self, dirname):
            if self.pending is self.accepted:
                return
            self.accepted = self.pending
            # Native coordinate-only hits would skip tracking from the new
            # anchor. The electronic point cache still verifies signed state
            # identity when evaluate() encounters a previously solved geometry.
            self.clearCalcs()
            if save is not None:
                save(self.accepted, False)

        def load_guess_files(self, dirname):
            self.pending = self.accepted

    engine = AnalyticEngine()

    options = dict(_GEOMETRIC_OPTIONS)
    if state != "S0":
        options.update(_GEOMETRIC_EXCITED_TRUST)
    # This is geomeTRIC's TRIC coordinate construction. Its optimization
    # API avoids the CLI driver's process-wide logging reconfiguration.
    internal = DelocalizedInternalCoordinates(molecule, build=True, connect=False, addcart=False)
    with TemporaryDirectory(prefix="pyscf-esd-geometric-") as folder:
        try:
            trajectory = Optimize(
                initial.coordinates.ravel().copy(), molecule, internal, engine,
                folder, OptParams(**options), print_info=False,
            )
        except (GeomOptNotConvergedError, GeomOptStructureError) as error:
            maximum = np.linalg.norm(gradient(engine.accepted), axis=1).max()
            raise ElectronicConvergenceError(
                f"{state} geomeTRIC failed to converge (last accepted maximum per-atom gradient "
                f"{maximum:.3g} Hartree/bohr): {error}"
            ) from error
    # Native convergence is checked before the accepted-step hook. Qualify
    # the exact electronic point just evaluated at the terminal geometry.
    coordinates = np.asarray(trajectory.xyzs[-1], dtype=float) * ang2bohr
    terminal = next((point for point in (engine.pending, engine.accepted)
                     if np.allclose(point.coordinates, coordinates, atol=1e-12, rtol=0)), None)
    if terminal is None:
        raise ElectronicConvergenceError(f"{state} geomeTRIC terminal geometry has no qualified electronic point")
    force = gradient(terminal)
    maximum = float(np.linalg.norm(force, axis=1).max())
    if maximum > stationary_tolerance:
        raise ElectronicConvergenceError(
            f"{state} geomeTRIC converged but its maximum per-atom gradient "
            f"{maximum:.3g} Hartree/bohr exceeds {stationary_tolerance:.3g} Hartree/bohr"
        )
    if save is not None:
        save(terminal, True)
    return terminal, {
        "optimization_trial_evaluations": engine.evaluations, "optimization_trial_cache_hits": engine.cache_hits,
        "geometric_converged_searches": 1,
    }


def _json(value):
    def numpy_scalar(item):
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"cannot serialize {type(item).__name__} in checkpoint settings")

    return json.dumps(value, sort_keys=True, allow_nan=False, default=numpy_scalar)


def _checkpoint_runtime(backend, optimizer):
    """Record the numerical libraries and optimizer settings required for resume."""
    import pyscf
    from pyscf.dft import libxc

    runtime = dict(numpy_version=np.__version__, pyscf_version=pyscf.__version__, libxc_version=libxc.__version__)
    if optimizer == "geometric":
        from geometric import __version__

        runtime["geometric_version"] = __version__
        runtime["geometric_settings"] = dict(
            coordinate_system="tric", convergence=_GEOMETRIC_OPTIONS, excited_trust_angstrom=_GEOMETRIC_EXCITED_TRUST,
        )
    if backend == "gpu":
        import cupy
        import gpu4pyscf

        runtime["cupy_version"] = cupy.__version__
        runtime["gpu4pyscf_version"] = gpu4pyscf.__version__
    return runtime


class OptimizationCheckpoint:
    """Stage-local atomic snapshots with an immutable run configuration."""

    def __init__(self, folder, session, *, requested, selected, resume, root_following, target):
        self.folder = Path(folder)
        if self.folder.exists() and not self.folder.is_dir():
            raise ValueError("optimization_checkpoint must be a directory")
        self.shape = session.initial_coordinates.shape
        self.nocc = session.initial_nocc
        self.nao = session.initial_nao
        recipe = asdict(session.settings)
        # The workflow can independently retry with stability recovery at
        # each point. Keep those solver settings in different directories.
        stability = recipe.pop("stability_checks")
        self.run_folder = self.folder / stability
        requested_settings = asdict(session.requested_settings)
        requested_settings.pop("stability_checks")
        identity = dict(
            schema_version=2, symbols=list(session.symbols), masses_amu=session.masses.tolist(),
            initial_coordinates_bohr=session.initial_coordinates.tolist(), backend=session.optimization_backend,
            settings=recipe, requested_settings=requested_settings, solvent=getattr(session, "solvent", None),
            target_index_at_s0=target,
            root_following=root_following, optimizer=requested, selected_optimizer=selected,
            coordinate_unit="bohr", energy_unit="Hartree", gradient_unit="Hartree/bohr",
            **_checkpoint_runtime(session.optimization_backend, selected),
        )
        self.config = _json(identity)
        manifest = self.folder / "configuration.npz"
        if manifest.exists():
            self._load(manifest, {"config"}, self.config)
        elif resume:
            raise ValueError(f"no optimization checkpoint to resume in {self.folder}")
        else:
            self.folder.mkdir(parents=True, exist_ok=True)
            try:
                self._write(manifest, replace_existing=False, config=self.config)
            except FileExistsError:
                self._load(manifest, {"config"}, self.config)
        self.config = _json({**identity, "stability_checks": stability})
        self.records = {}
        if self.run_folder.is_dir():
            for path in self.run_folder.glob("S[01]*.npz"):
                if not resume:
                    raise ValueError(f"optimization checkpoint already exists at {path}; request resume_optimization")
                if re.fullmatch(r"S[01](?:_(?:minus|plus)){0,3}", path.stem) is None:
                    raise ValueError(f"invalid optimization checkpoint stage {path}")
                self.records[path.stem] = self._load_record(path)
        for stage in self.records:
            parent, separator, _ = stage.rpartition("_")
            if separator and (parent not in self.records or not bool(self.records[parent]["optimizer_converged"])):
                raise ValueError(f"optimization checkpoint branch {stage} has no terminal parent geometry")

    @staticmethod
    def _write(path, **fields):
        from .cpu_workflow import _write_checkpoint

        _write_checkpoint(path, **fields)

    @staticmethod
    def _load(path, required, config):
        try:
            with np.load(path, allow_pickle=False) as opened:
                data = dict(opened)
            if set(data) != required or data["config"].shape != () or data["config"].dtype.kind != "U":
                raise ValueError("unexpected checkpoint fields")
            if data["config"].item() != config:
                raise ValueError("checkpoint uses a different calculation")
            return data
        except (ValueError, OSError, TypeError, EOFError, BadZipFile) as error:
            raise ValueError(f"invalid optimization checkpoint {path}: {error}") from error

    def _load_record(self, path):
        keys = {
            "config", "coordinates", "seed_coordinates", "gradient", "energy", "coeff",
            "optimizer_converged", "root", "phase", "amplitude", "root_count",
            "seed_coeff", "seed_amplitude", "seed_phase", "seed_root",
        }
        data = self._load(path, keys, self.config)
        same_shape = {
            "coordinates": self.shape, "seed_coordinates": self.shape, "gradient": self.shape, "energy": (),
        }
        if any(data[key].dtype.kind != "f" or data[key].shape != shape or not np.isfinite(data[key]).all()
               for key, shape in same_shape.items()):
            raise ValueError(f"invalid optimization checkpoint coordinates, energy or gradient in {path}")
        coeff = data["coeff"]
        if (coeff.dtype.kind != "f" or coeff.ndim != 2 or coeff.shape[0] != self.nao
                or not self.nocc <= coeff.shape[1] <= self.nao or not np.isfinite(coeff).all()):
            raise ValueError(f"invalid optimization checkpoint orbital coefficients in {path}")
        if (data["optimizer_converged"].shape != () or data["optimizer_converged"].dtype.kind != "b"
                or any(data[key].shape != () or data[key].dtype.kind not in "iu"
                       for key in ("root", "phase", "root_count", "seed_phase", "seed_root"))):
            raise ValueError(f"invalid optimization checkpoint state metadata in {path}")
        root, phase, count = (int(data[key]) for key in ("root", "phase", "root_count"))
        amplitude = data["amplitude"]
        seed_coeff, seed_amplitude = data["seed_coeff"], data["seed_amplitude"]
        seed_phase, seed_root = int(data["seed_phase"]), int(data["seed_root"])
        if any(array.dtype.kind != "f" for array in (amplitude, seed_coeff, seed_amplitude)):
            raise ValueError(f"invalid optimization checkpoint state anchor in {path}")
        if path.name.startswith("S0"):
            valid_state = (
                (root, phase, count, seed_phase, seed_root) == (-1, 0, 0, 0, -1)
                and amplitude.shape == seed_coeff.shape == seed_amplitude.shape == (0,)
            )
        else:
            pairs = self.nocc * (coeff.shape[1] - self.nocc)
            valid_state = (
                0 <= root < count <= pairs and phase in (-1, 1)
                and (root < count - 1 or count == pairs)
                and amplitude.shape == (self.nocc, coeff.shape[1] - self.nocc)
                and np.isfinite(amplitude).all()
                and np.isclose(np.linalg.norm(amplitude), np.sqrt(0.5), rtol=1e-5)
                and seed_coeff.ndim == 2 and seed_coeff.shape[0] == self.nao
                and self.nocc < seed_coeff.shape[1] <= self.nao and np.isfinite(seed_coeff).all()
                and seed_amplitude.shape == (self.nocc, seed_coeff.shape[1] - self.nocc)
                and np.isfinite(seed_amplitude).all()
                and np.isclose(np.linalg.norm(seed_amplitude), np.sqrt(0.5), rtol=1e-5)
                and seed_phase in (-1, 1) and 0 <= seed_root < self.nocc * (seed_coeff.shape[1] - self.nocc)
            )
        if not valid_state:
            raise ValueError(f"invalid optimization checkpoint state anchor in {path}")
        return data

    def load(self, stage, seed):
        data = self.records.get(stage)
        if data is None:
            return None
        if not np.allclose(data["seed_coordinates"], seed.coordinates, atol=1e-10, rtol=0):
            raise ValueError(f"optimization checkpoint {stage} belongs to a different stationary reference or branch")
        return data

    def save(self, stage, seed, point, force, converged):
        if stage.startswith("S0"):
            coeff = point.seed.mo_coeff
            root, phase, count = -1, 0, 0
            amplitude = np.empty(0)
            seed_coeff, seed_amplitude = np.empty(0), np.empty(0)
            seed_root, seed_phase = -1, 0
        else:
            coeff = point.point.mo_coeff
            root, phase = point.root, point.phase
            amplitude = point.point.amplitudes[root]
            count = len(point.point.excitation_energies_hartree)
            seed_coeff, seed_amplitude = seed.point.mo_coeff, seed.point.amplitudes[seed.root]
            seed_root, seed_phase = seed.root, seed.phase
        self.run_folder.mkdir(exist_ok=True)
        self._write(
            self.run_folder / f"{stage}.npz", config=self.config, coordinates=point.coordinates,
            seed_coordinates=seed.coordinates, gradient=force, energy=float(point.energy),
            coeff=coeff, optimizer_converged=converged, root=root, phase=phase,
            amplitude=amplitude, root_count=count, seed_coeff=seed_coeff,
            seed_amplitude=seed_amplitude, seed_phase=seed_phase, seed_root=seed_root,
        )
