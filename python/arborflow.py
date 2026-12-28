"""GPU-resident probe and control interface for the 3D ArborFlow solver.

Uses the CUDA stream of the current CuPy or PyTorch context. Positions and
actions must be contiguous float64 GPU buffers on the same device. Returned
arrays belong to the caller and survive subsequent time steps.
"""
import ctypes as ct
import os
from pathlib import Path
from threading import Lock


class _Config(ct.Structure):
    _fields_ = [(k, ct.c_int) for k in
                ("roots", "level", "layers", "adapt_every", "directional")]
    _fields_ += [(k, ct.c_double) for k in
                 ("dt", "nu", "wale", "radius", "speed", "heave", "spin", "stretch")]
    _fields_ += [("pivot", ct.c_double * 3), ("surface", ct.c_char_p)]


class _Case(ct.Structure):
    _fields_ = [(k, ct.c_double) for k in ("background", "drive", "bend")]
    _fields_ += [("mode", ct.c_char_p)]


class _Health(ct.Structure):
    _fields_ = [(k, ct.c_int) for k in ("step", "leaves", "changes", "failures")]
    _fields_ += [(k, ct.c_double) for k in
                 ("energy", "energy_tangent", "flux_divergence", "finite")]


class _ControlLibrary(ct.CDLL):
    """Also read pre-rename libraries retained by existing simulations."""

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if not name.startswith("arborflow_"):
                raise
            return getattr(self, "diffibm_" + name[len("arborflow_"):])


def _library(path):
    if path is None:
        default = Path(__file__).resolve().parents[1]/"build"/"libarborflow_control.so"
        path = os.environ.get("ARBORFLOW_LIBRARY", os.environ.get("DIFFIBM_LIBRARY", default))
    lib = _ControlLibrary(os.fspath(path))
    ptr, integer = ct.c_void_p, ct.c_int
    lib.arborflow_create_interface.argtypes = [ct.POINTER(_Config), ct.POINTER(_Case),
                                            ct.c_double, ct.c_double, integer, integer]
    lib.arborflow_create_interface.restype = ptr
    if hasattr(lib, "arborflow_create_design"):
        lib.arborflow_create_design.argtypes = lib.arborflow_create_interface.argtypes + [
            ptr, ptr, integer, ptr]
        lib.arborflow_create_design.restype = ptr
    lib.arborflow_step.argtypes = [ptr, integer, integer, ptr, ptr, integer, ptr, ptr]
    lib.arborflow_step.restype = integer
    lib.arborflow_load.argtypes = [ptr, ptr, ptr]
    lib.arborflow_load.restype = integer
    if hasattr(lib, "arborflow_leaf_layout"):
        lib.arborflow_leaf_layout.argtypes = [ptr, ptr, integer, ptr]
        lib.arborflow_leaf_layout.restype = integer
    lib.arborflow_facet_count.argtypes = [ptr]
    lib.arborflow_facet_count.restype = integer
    lib.arborflow_surface_load.argtypes = [ptr, ptr, ptr, integer, ptr]
    lib.arborflow_surface_load.restype = integer
    lib.arborflow_sample_surface.argtypes = [ptr, ptr, integer, ptr, ptr]
    lib.arborflow_sample_surface.restype = integer
    lib.arborflow_section.argtypes = [ptr, ptr, ptr, integer, ptr, ptr, ptr]
    lib.arborflow_section.restype = integer
    lib.arborflow_friction_zeros.argtypes = [ptr, ptr, ptr, integer, ptr, ptr]
    lib.arborflow_friction_zeros.restype = integer
    lib.arborflow_health.argtypes = [ptr, ct.POINTER(_Health)]
    lib.arborflow_health.restype = integer
    lib.arborflow_destroy.argtypes = [ptr]
    lib.arborflow_destroy.restype = None
    lib.arborflow_error.argtypes = []
    lib.arborflow_error.restype = ct.c_char_p
    return lib


class FlowEnv:
    """One independent trajectory. A step holds a spin increment in rad/time.

    For directional=False, step accepts shape (1,) and returns (N,5) with
    columns [u,v,w,modified_pressure,valid]. Invalid locations are zeroed.
    For directional=True the input has shape (2,) and the output (N,5,2).
    The last dimension always means [value, directional derivative]. This
    propagates a forward sensitivity along the whole action history. It
    does not register a PyTorch backward function.

    vertex_offset and vertex_direction are optional [N,3] CUDA arrays in
    input vertex order. The first changes the reference positions before
    motion. The second seeds one derivative in directional mode. Both
    are copied once and retained through resets. With a bend mode their
    z components must be zero.

    With bend_mode, use two actions (spin offset and mode rate), shape
    (2,) or (2,2) with tangents. The actuator rate is integrated on the
    device in addition to the sinusoidal bend amplitude.

    For a zero-thickness mid-surface set membrane=True, provide
    surface, and omit stretch. Add membrane_shift=True to anchor the
    reconstruction at the physical sheet instead of the two offset faces.
    membrane_moment=True also compensates the effective thickness in the
    projection. It includes mid-surface recovery. Either physical
    recovery accepts an additional spanwise bend_mode.
    wall_band=True keeps the recovery region of an imported wall at
    the finest requested level on each layout update.
    commuting_transfer=True transfers the weak divergence with the
    velocity whenever octree leaves split or merge.
    smooth_solid=True regularizes the kernel and ghost ray where several
    triangles compete. Only for a closed imported solid. The actual
    material surface and the refinement triangles remain unchanged.
    smooth_upwind=True uses the C2 flux through reversals for both
    the primal and the directional solver.
    probe_gap is measured from the outer edge
    of the kernel in finest-cell widths. periodic_surface=True moves a
    compact triangle mesh across periodic seams with its pivot.
    """

    def __init__(self, probes, *, steps_per_action=4, roots=8, level=3, layers=2,
                 adapt_every=1, directional=False, dt=0.0005, nu=0.001, wale=0.5,
                 radius=0.125, speed=0.45, heave=0.035, spin=1., stretch=None,
                 pivot=(0.375, 0.5, 0.5), surface=None, library=None,
                 background=0., drive=0., bend_mode=None, bend=0., wake_tol=0.,
                 probe_gap=1., membrane=False, periodic_surface=False, membrane_shift=False,
                 membrane_moment=False, wall_band=False, commuting_transfer=False, smooth_upwind=False,
                 vertex_offset=None, vertex_direction=None, smooth_solid=False):
        self._handle = None
        self._lock = Lock()
        if not isinstance(steps_per_action, int) or not 0 < steps_per_action < 2**31:
            raise ValueError("steps_per_action must be a positive 32-bit integer")
        if len(pivot) != 3:
            raise ValueError("pivot must have three coordinates")
        for arg in (roots, level, layers, adapt_every):
            if not isinstance(arg, int) or not 0 <= arg < 2**31:
                raise ValueError("invalid grid or update parameter")
        if (membrane_shift or membrane_moment) and not membrane:
            raise ValueError("sheet recovery requires membrane=True")
        if stretch is None:
            stretch = 0. if membrane else .1
        if membrane and (surface is None or stretch != 0):
            raise ValueError("membrane requires a mid-surface without stretch")
        if membrane and bend_mode is not None and not (membrane_shift or membrane_moment):
            raise ValueError("membrane bending requires membrane_shift or membrane_moment")
        if smooth_solid and (surface is None or membrane):
            raise ValueError("smooth_solid requires an imported closed surface")
        if wall_band and surface is None:
            raise ValueError("wall_band requires an imported surface")
        if periodic_surface and surface is None:
            raise ValueError("periodic_surface requires an imported surface")
        self._steps = steps_per_action
        self._directional = bool(directional)
        self._flexible = bend_mode is not None
        if self._flexible and surface is None:
            raise ValueError("bend_mode requires a reference surface")
        if not self._flexible and bend != 0:
            raise ValueError("bend requires a spanwise mode")
        self._torch = type(probes).__module__.split(".")[0] == "torch"
        if self._torch:
            import torch as xp
            if not probes.is_cuda:
                raise ValueError("probes must be on a CUDA device")
            self._device = probes.device.index
        else:
            import cupy as xp
            if not isinstance(probes, xp.ndarray):
                raise TypeError("probes must be a CUDA tensor or CuPy array")
            self._device = probes.device.id
        self._xp = xp
        self._coords = probes
        self._shape = tuple(probes.shape)
        if probes.ndim != 2 or probes.shape[1] != 3 or not 0 < probes.shape[0] < 2**30:
            raise ValueError("expected nonempty [N,3] coordinates")
        self._check(probes)
        if vertex_direction is not None and not self._directional:
            raise ValueError("vertex_direction requires directional=True")
        vertices = 0
        for array in (vertex_offset, vertex_direction):
            if array is None:
                continue
            if surface is None:
                raise ValueError("vertex designs require an imported surface")
            self._check(array)
            if array.ndim != 2 or array.shape[1] != 3 or not 0 < array.shape[0] < 2**31:
                raise ValueError("expected a nonempty [N,3] vertex array")
            if vertices and vertices != array.shape[0]:
                raise ValueError("vertex arrays must have matching shapes")
            vertices = array.shape[0]
        self._lib = _library(library)
        cfg = _Config(roots, level, layers, adapt_every, self._directional, dt, nu,
                      wale, radius, speed, heave, spin, stretch, (ct.c_double*3)(*pivot),
                      None if surface is None else os.fsencode(surface))
        scenario = _Case(background, drive, bend,
                         None if bend_mode is None else os.fsencode(bend_mode))
        with self._guard():
            wall_type = 3 if membrane_moment else 2 if membrane_shift else int(bool(membrane))
            if wall_band:
                wall_type |= 256  # ARBORFLOW_WALL_BAND
            if commuting_transfer:
                wall_type |= 512  # ARBORFLOW_COMMUTING_TRANSFER
            if smooth_upwind:
                wall_type |= 1024  # ARBORFLOW_SMOOTH_UPWIND
            if smooth_solid:
                wall_type |= 2048  # ARBORFLOW_SMOOTH_SOLID
            args = (ct.byref(cfg), ct.byref(scenario), wake_tol, probe_gap, wall_type,
                    int(periodic_surface))
            if vertices:
                if not hasattr(self._lib, "arborflow_create_design"):
                    raise RuntimeError("rebuild arborflow_control with vertex design support")
                self._handle = self._lib.arborflow_create_design(
                    *args, self._pointer(vertex_offset) if vertex_offset is not None else None,
                    self._pointer(vertex_direction) if vertex_direction is not None else None,
                    vertices, self._stream())
            else:
                self._handle = self._lib.arborflow_create_interface(*args)
            if not self._handle:
                raise RuntimeError(self._error())

    def _guard(self):
        if self._torch:
            return self._xp.cuda.device(self._device)
        return self._xp.cuda.Device(self._device)

    def _check(self, tensor):
        if self._torch:
            valid = (isinstance(tensor, self._xp.Tensor) and tensor.is_cuda
                     and tensor.device.index == self._device and tensor.is_contiguous()
                     and not tensor.requires_grad)
        else:
            valid = (isinstance(tensor, self._xp.ndarray) and tensor.device.id == self._device
                     and tensor.flags.c_contiguous)
        if not valid or tensor.dtype != self._xp.float64:
            raise ValueError("expected contiguous float64 data on the solver GPU without autograd")

    def _pointer(self, tensor):
        if not self._torch:
            return tensor.data.ptr
        tensor.record_stream(self._xp.cuda.current_stream())
        return tensor.data_ptr()

    def _error(self):
        return self._lib.arborflow_error().decode()

    def _stream(self):
        if self._torch:
            return self._xp.cuda.current_stream().cuda_stream
        return self._xp.cuda.get_current_stream().ptr

    def _output(self, shape):
        if self._torch:
            return self._coords.new_empty(shape), self._stream()
        return self._xp.empty(shape, dtype=self._xp.float64), self._stream()

    def _sample(self, reset, action=None):
        with self._lock, self._guard():
            if not self._handle:
                raise RuntimeError("closed environment")
            self._check(self._coords)
            if tuple(self._coords.shape) != self._shape:
                raise ValueError("cannot resize a borrowed probe buffer")
            n = self._shape[0]
            shape = (n, 5, 2) if self._directional else (n, 5)
            out, stream = self._output(shape)
            code = self._lib.arborflow_step(
                self._handle, reset, self._steps if action is not None else 0,
                self._pointer(action) if action is not None else None,
                self._pointer(self._coords), n, self._pointer(out), stream)
            if code:
                raise RuntimeError(self._error())
            return out

    def step(self, action):
        self._check(action)
        shape = (2,) if self._directional else (1,)
        if self._flexible:
            shape = (2, 2) if self._directional else (2,)
        if action.shape != shape:
            raise ValueError(f"expected action shape {shape}")
        return self._sample(False, action)

    def reset(self):
        return self._sample(True)

    def observe(self):
        return self._sample(False)

    def load(self):
        """Return GPU [Fx, Fy, Fz, interval, valid], or [5,2] with tangents.

        The first call after construction or reset supplies a baseline and
        returns valid=0. Each later call averages from the previous sample.
        Calling load twice at one step returns the same force.
        """
        with self._lock, self._guard():
            if not self._handle:
                raise RuntimeError("closed environment")
            self._check(self._coords)
            out, stream = self._output((5, 2) if self._directional else (5,))
            if self._lib.arborflow_load(self._handle, self._pointer(out), stream):
                raise RuntimeError(self._error())
            return out

    def leaf_layout(self):
        """Snapshot [N,2] int64 Morton codes and levels on the solver GPU.

        Compare within one root lattice and maximum level. A snapshot
        covers the current step only, without cut flags or ghost choices.
        """
        with self._lock, self._guard():
            if not self._handle:
                raise RuntimeError("closed environment")
            if not hasattr(self._lib, "arborflow_leaf_layout"):
                raise RuntimeError("rebuild arborflow_control with leaf layout support")
            copy = self._lib.arborflow_leaf_layout
            n = copy(self._handle, None, 0, None)
            if n <= 0:
                raise RuntimeError(self._error())
            shape = (n, 2)
            if self._torch:
                out = self._coords.new_empty(shape, dtype=self._xp.int64)
            else:
                out = self._xp.empty(shape, dtype=self._xp.int64)
            if copy(self._handle, self._pointer(out), n, self._stream()) != n:
                raise RuntimeError(self._error())
            return out

    def surface_load(self):
        """Return GPU (total, facets) for the current imported surface.

        total [12] holds pressure force, viscous force, moment, area,
        coverage and validity. facets [N,12] holds pressure (jump for a
        membrane), viscous traction, normal, area, moment and coverage.
        Directional mode appends a [value, tangent] dimension to each.
        Use only complete facets. This does not advance the load window.
        At startup multiply force by dt for the pressure impulse.
        """
        with self._lock, self._guard():
            if not self._handle:
                raise RuntimeError("closed environment")
            count = self._lib.arborflow_facet_count(self._handle)
            if not count:
                raise ValueError("surface_load requires an imported triangle mesh")
            self._check(self._coords)
            shape = (12, 2) if self._directional else (12,)
            total, stream = self._output(shape)
            facets, _ = self._output((count, *shape))
            if self._lib.arborflow_surface_load(self._handle, self._pointer(total),
                                              self._pointer(facets), count, stream):
                raise RuntimeError(self._error())
            return total, facets

    def sample_surface(self, sites):
        """Sample either side of moving material points on the GPU.

        Each FP64 input row is [triangle, b, c, side]. Use the original
        zero-based triangle index, vertex weights (1-b-c,b,c) and side
        +1 for the oriented normal. Only a membrane allows side -1.
        Output rows [pressure, shear_xyz, normal_xyz, point_xyz, mean,
        valid, shear_valid] use the same pressure gauge as surface_load.
        Add mean to compare with the pressure gauge of observe(). The
        point stays on the material triangle for either sheet treatment.
        At initialization pressure times dt gives the pressure impulse
        and shear_valid is zero. Invalid samples are zeroed.
        Directional mode appends [value, tangent] to the output shape.
        """
        with self._lock, self._guard():
            if not self._handle:
                raise RuntimeError("closed environment")
            if not self._lib.arborflow_facet_count(self._handle):
                raise ValueError("sample_surface requires an imported triangle mesh")
            self._check(sites)
            if sites.ndim != 2 or sites.shape[1] != 4 or not 0 < sites.shape[0] < 2**31:
                raise ValueError("expected nonempty [N,4] surface addresses")
            n = sites.shape[0]
            out, stream = self._output((n, 13, 2) if self._directional else (n, 13))
            if self._lib.arborflow_sample_surface(self._handle, self._pointer(sites), n,
                                                self._pointer(out), stream):
                raise RuntimeError(self._error())
            return out

    def _line(self, data, stations, width, reference=None):
        with self._lock, self._guard():
            if not self._handle:
                raise RuntimeError("closed environment")
            self._check(data)
            self._check(stations)
            if stations.ndim != 1 or not 2 <= len(stations) < 2**31:
                raise ValueError("expected at least two ordered surface stations")
            n = len(stations)
            tail = (2,) if self._directional else ()
            if data.shape != (n, width, *tail):
                raise ValueError("incompatible section data")
            out, stream = self._output((n, 4, *tail))
            args = self._handle, self._pointer(data), self._pointer(stations), n
            if width == 13:
                self._check(reference)
                if reference.shape != (3, *tail):
                    raise ValueError("expected [reference pressure, dynamic pressure, pressure valid]")
                code = self._lib.arborflow_section(*args, self._pointer(reference),
                                                 self._pointer(out), stream)
            else:
                code = self._lib.arborflow_friction_zeros(*args, self._pointer(out), stream)
            if code:
                raise RuntimeError(self._error())
            return out

    def section(self, samples, stations, reference):
        """Evaluate Cp and signed Cf on one ordered, open surface curve.

        samples are the rows from sample_surface. stations [N] is a fixed
        strictly increasing material coordinate, ordered downstream.
        Supply [p_ref, dynamic_pressure, pressure_valid] in the volume
        probe gauge. The device output contains [Cp, Cf, Cp_valid, Cf_valid].
        In directional mode the reference and output have a trailing
        [value, tangent] dimension. The initial impulse is excluded.
        """
        return self._line(samples, stations, 13, reference)

    def friction_zeros(self, coefficients, stations):
        """Return [station, slope, kind, regular] per input station.

        A strict Cf crossing between i and i+1 occupies row i. Kind is
        -1 for a falling crossing and +1 for a rising crossing. Isolated
        exact nodal zeros have regular=0. A zero kind means no crossing.
        Retain only valid, regular brackets for directional derivatives.
        """
        return self._line(coefficients, stations, 4)

    def report(self):
        """Synchronize to retrieve health scalars. Not required inside the rollout."""
        with self._lock, self._guard():
            if not self._handle:
                raise RuntimeError("closed environment")
            data = _Health()
            if self._lib.arborflow_health(self._handle, ct.byref(data)):
                raise RuntimeError(self._error())
            return {k: getattr(data, k) for k, _ in data._fields_}

    def close(self):
        if self._handle:
            with self._lock, self._guard():
                self._lib.arborflow_destroy(self._handle)
                self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()
