"""Thin Python wrapper around the Rust core and HPC numerical methods library.

All underlying numerical algorithms live in ``iem/numerical_methods_hpc.rs``
(compiled to ``iem/libnumerical_methods_hpc.so``, linking system ``liblapacke``
and using ``std::thread::scope`` for multicore parallelism). This module exposes
a clean NumPy/SciPy Python interface over those Rust C-ABI entry points:

Core routines (``iem/NUMERICAL_METHODS.md``):
- ``calculate_sparsity``
- ``compute_svd``
- ``invert_dense_matrix``, ``invert_sparse_matrix``, ``invert_matrix``
- ``diagonalize_matrix``
- ``explicit_euler_step``, ``implicit_euler_step``, ``midpoint_step``, ``rk4_step``
- ``solve_ode``, ``solve_ode_pde``

Multicore HPC routines (``iem/numerical_methods_hpc.rs``):
- ``parallel_sparse_matvec``
- ``parallel_sparse_solve_cg``
- ``parallel_sparse_solve_bicgstab``
- ``parallel_sparse_lu_solve``
- ``parallel_solve_ode_pde_batch``
- ``parallel_fd_jacobian``

All time variables ``t`` and step sizes ``dt`` use consistent SI time units
(seconds, s); state variables ``y`` and rates ``dy/dt`` carry consistent SI
units determined by the calling physics module.
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import sparse as scipy_sparse

__all__ = [
    "DEFAULT_FD_EPS",
    "DEFAULT_IMPLICIT_MAX_ITER",
    "DEFAULT_IMPLICIT_TOL",
    "DEFAULT_KRYLOV_MAX_ITER",
    "DEFAULT_KRYLOV_TOL",
    "DEFAULT_SINGULAR_TOL",
    "DEFAULT_SPARSITY_THRESHOLD",
    "DEFAULT_ZERO_TOL",
    "DiagonalizationResult",
    "KrylovSolution",
    "ODESolution",
    "SVDResult",
    "SparsityResult",
    "calculate_sparsity",
    "compute_svd",
    "diagonalize_matrix",
    "explicit_euler_step",
    "implicit_euler_step",
    "invert_dense_matrix",
    "invert_matrix",
    "invert_sparse_matrix",
    "midpoint_step",
    "parallel_fd_jacobian",
    "parallel_solve_ode_pde_batch",
    "parallel_sparse_lu_solve",
    "parallel_sparse_matvec",
    "parallel_sparse_solve_bicgstab",
    "parallel_sparse_solve_cg",
    "rk4_step",
    "solve_ode",
    "solve_ode_pde",
]

# ---------------------------------------------------------------------------
# Module-level numerical tolerances and Rust ABI constants
# ---------------------------------------------------------------------------

DEFAULT_ZERO_TOL: float = 1e-12
DEFAULT_SPARSITY_THRESHOLD: float = 0.5
DEFAULT_SINGULAR_TOL: float = 1e-12
DEFAULT_IMPLICIT_TOL: float = 1e-10
DEFAULT_IMPLICIT_MAX_ITER: int = 50
DEFAULT_FD_EPS: float = 1e-7
DEFAULT_KRYLOV_TOL: float = 1e-10
DEFAULT_KRYLOV_MAX_ITER: int = 1000

_STATUS_OK = 0
_STATUS_INVALID_ARG = 1
_STATUS_SINGULAR = 2
_STATUS_DEFECTIVE = 3
_STATUS_NO_CONVERGENCE = 4
_STATUS_LAPACK_ERROR = 5
_STATUS_CALLBACK_ERROR = 6

_METHOD_CODES: dict[str, int] = {
    "explicit_euler": 0,
    "implicit_euler": 1,
    "midpoint": 2,
    "rk4": 3,
}

# ---------------------------------------------------------------------------
# Type aliases and structured return types
# ---------------------------------------------------------------------------

MatrixLike = Union[ArrayLike, scipy_sparse.spmatrix, scipy_sparse.sparray]
StateLike = Union[float, ArrayLike]
RHSFunc = Callable[[StateLike, float], StateLike]
JacobianFunc = Callable[[StateLike, float], Union[MatrixLike, float]]
SpatialOperator = Union[MatrixLike, RHSFunc]


class SparsityResult(NamedTuple):
    """Summary of matrix sparsity metrics computed in Rust."""

    is_sparse: bool
    sparsity_ratio: float
    density: float
    nnz: int
    total_elements: int


class SVDResult(NamedTuple):
    """Singular value decomposition ``A = U @ diag(singular_values) @ Vh``."""

    u: NDArray
    singular_values: NDArray[np.float64]
    vh: NDArray


class DiagonalizationResult(NamedTuple):
    """Eigenvalue diagonalization ``A = P @ D @ P^{-1}``."""

    eigenvalues: NDArray[np.complex128]
    diagonal: NDArray[np.complex128]
    eigenvectors: NDArray[np.complex128]
    eigenvectors_inv: NDArray[np.complex128]


class ODESolution(NamedTuple):
    """Time history produced by ``solve_ode``, ``solve_ode_pde``, or batch solver."""

    t: NDArray[np.float64]
    y: NDArray[np.float64]


class KrylovSolution(NamedTuple):
    """Solution vector and iteration count from a Rust Krylov solver."""

    x: NDArray[np.float64]
    iterations: int


# ---------------------------------------------------------------------------
# C-ABI ctypes structs, callback signatures, and shared library loader
# ---------------------------------------------------------------------------

_C_DOUBLE_P = ctypes.POINTER(ctypes.c_double)
_C_SIZE_T_P = ctypes.POINTER(ctypes.c_size_t)
_USIZE_DTYPE = np.dtype(np.uintp)

_RHS_CB_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int,
    _C_DOUBLE_P,
    ctypes.c_double,
    _C_DOUBLE_P,
    ctypes.c_size_t,
)
_JAC_CB_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int,
    _C_DOUBLE_P,
    ctypes.c_double,
    _C_DOUBLE_P,
    ctypes.c_size_t,
)
_NULL_RHS_CB = _RHS_CB_TYPE(0)
_NULL_JAC_CB = _JAC_CB_TYPE(0)


class _CSparsityMetrics(ctypes.Structure):
    _fields_ = [
        ("is_sparse", ctypes.c_uint8),
        ("sparsity_ratio", ctypes.c_double),
        ("density", ctypes.c_double),
        ("nnz", ctypes.c_size_t),
        ("total_elements", ctypes.c_size_t),
    ]


class _CCsrMatrixOut(ctypes.Structure):
    _fields_ = [
        ("nrows", ctypes.c_size_t),
        ("ncols", ctypes.c_size_t),
        ("nnz", ctypes.c_size_t),
        ("indptr", _C_SIZE_T_P),
        ("indices", _C_SIZE_T_P),
        ("data", _C_DOUBLE_P),
    ]


def _load_rust_library() -> ctypes.CDLL:
    """Load the compiled Rust shared library and declare all FFI signatures."""
    lib_path = Path(__file__).with_name("libnumerical_methods_hpc.so")
    if not lib_path.is_file():
        src_path = Path(__file__).with_name("numerical_methods_hpc.rs")
        raise RuntimeError(
            f"Compiled Rust library not found at {lib_path}. Build it with:\n"
            f"  rustc --edition=2021 --crate-type=cdylib -O {src_path} -o {lib_path}"
        )

    lib = ctypes.CDLL(str(lib_path))

    lib.iem_free_csr_f64.argtypes = [ctypes.POINTER(_CCsrMatrixOut)]
    lib.iem_free_csr_f64.restype = None

    lib.iem_sparsity_dense_f64.argtypes = [
        _C_DOUBLE_P,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(_CSparsityMetrics),
    ]
    lib.iem_sparsity_dense_f64.restype = ctypes.c_int

    lib.iem_sparsity_dense_c64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(_CSparsityMetrics),
    ]
    lib.iem_sparsity_dense_c64.restype = ctypes.c_int

    lib.iem_sparsity_csr_f64.argtypes = [
        ctypes.c_size_t,
        ctypes.c_size_t,
        _C_SIZE_T_P,
        _C_SIZE_T_P,
        _C_DOUBLE_P,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(_CSparsityMetrics),
    ]
    lib.iem_sparsity_csr_f64.restype = ctypes.c_int

    lib.iem_svd_f64.argtypes = [
        _C_DOUBLE_P,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint8,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
    ]
    lib.iem_svd_f64.restype = ctypes.c_int

    lib.iem_svd_c64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_uint8,
        ctypes.c_void_p,
        _C_DOUBLE_P,
        ctypes.c_void_p,
    ]
    lib.iem_svd_c64.restype = ctypes.c_int

    lib.iem_invert_dense_f64.argtypes = [
        _C_DOUBLE_P,
        ctypes.c_size_t,
        ctypes.c_double,
        _C_DOUBLE_P,
    ]
    lib.iem_invert_dense_f64.restype = ctypes.c_int

    lib.iem_invert_dense_c64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_void_p,
    ]
    lib.iem_invert_dense_c64.restype = ctypes.c_int

    lib.iem_invert_sparse_csr_f64.argtypes = [
        ctypes.c_size_t,
        _C_SIZE_T_P,
        _C_SIZE_T_P,
        _C_DOUBLE_P,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_size_t,
        ctypes.POINTER(_CCsrMatrixOut),
    ]
    lib.iem_invert_sparse_csr_f64.restype = ctypes.c_int

    lib.iem_diagonalize_f64.argtypes = [
        _C_DOUBLE_P,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.iem_diagonalize_f64.restype = ctypes.c_int

    lib.iem_diagonalize_c64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.iem_diagonalize_c64.restype = ctypes.c_int

    lib.iem_explicit_euler_step.argtypes = [
        _RHS_CB_TYPE,
        _C_DOUBLE_P,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_double,
        _C_DOUBLE_P,
    ]
    lib.iem_explicit_euler_step.restype = ctypes.c_int

    lib.iem_midpoint_step.argtypes = [
        _RHS_CB_TYPE,
        _C_DOUBLE_P,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_double,
        _C_DOUBLE_P,
    ]
    lib.iem_midpoint_step.restype = ctypes.c_int

    lib.iem_rk4_step.argtypes = [
        _RHS_CB_TYPE,
        _C_DOUBLE_P,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_double,
        _C_DOUBLE_P,
    ]
    lib.iem_rk4_step.restype = ctypes.c_int

    lib.iem_implicit_euler_step.argtypes = [
        _RHS_CB_TYPE,
        _JAC_CB_TYPE,
        _C_DOUBLE_P,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_size_t,
        ctypes.c_double,
        _C_DOUBLE_P,
    ]
    lib.iem_implicit_euler_step.restype = ctypes.c_int

    lib.iem_time_grid_len.argtypes = [
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        _C_SIZE_T_P,
    ]
    lib.iem_time_grid_len.restype = ctypes.c_int

    lib.iem_solve_ode.argtypes = [
        _RHS_CB_TYPE,
        _JAC_CB_TYPE,
        _C_DOUBLE_P,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_size_t,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
    ]
    lib.iem_solve_ode.restype = ctypes.c_int

    lib.iem_solve_ode_pde_csr.argtypes = [
        ctypes.c_size_t,
        _C_SIZE_T_P,
        _C_SIZE_T_P,
        _C_DOUBLE_P,
        ctypes.c_size_t,
        _RHS_CB_TYPE,
        _JAC_CB_TYPE,
        _C_DOUBLE_P,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_size_t,
        ctypes.c_size_t,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
    ]
    lib.iem_solve_ode_pde_csr.restype = ctypes.c_int

    lib.iem_solve_ode_pde_batch_csr_parallel.argtypes = [
        ctypes.c_size_t,
        _C_SIZE_T_P,
        _C_SIZE_T_P,
        _C_DOUBLE_P,
        ctypes.c_size_t,
        _C_DOUBLE_P,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_size_t,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
    ]
    lib.iem_solve_ode_pde_batch_csr_parallel.restype = ctypes.c_int

    lib.iem_csr_matvec_parallel.argtypes = [
        ctypes.c_size_t,
        ctypes.c_size_t,
        _C_SIZE_T_P,
        _C_SIZE_T_P,
        _C_DOUBLE_P,
        ctypes.c_size_t,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
        ctypes.c_size_t,
    ]
    lib.iem_csr_matvec_parallel.restype = ctypes.c_int

    lib.iem_csr_solve_cg_parallel.argtypes = [
        ctypes.c_size_t,
        _C_SIZE_T_P,
        _C_SIZE_T_P,
        _C_DOUBLE_P,
        ctypes.c_size_t,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
        ctypes.c_double,
        ctypes.c_size_t,
        ctypes.c_size_t,
        _C_SIZE_T_P,
    ]
    lib.iem_csr_solve_cg_parallel.restype = ctypes.c_int

    lib.iem_csr_solve_bicgstab_parallel.argtypes = [
        ctypes.c_size_t,
        _C_SIZE_T_P,
        _C_SIZE_T_P,
        _C_DOUBLE_P,
        ctypes.c_size_t,
        _C_DOUBLE_P,
        _C_DOUBLE_P,
        ctypes.c_double,
        ctypes.c_size_t,
        ctypes.c_size_t,
        _C_SIZE_T_P,
    ]
    lib.iem_csr_solve_bicgstab_parallel.restype = ctypes.c_int

    lib.iem_csr_lu_solve_multi_rhs_parallel.argtypes = [
        ctypes.c_size_t,
        _C_SIZE_T_P,
        _C_SIZE_T_P,
        _C_DOUBLE_P,
        ctypes.c_size_t,
        _C_DOUBLE_P,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_size_t,
        _C_DOUBLE_P,
    ]
    lib.iem_csr_lu_solve_multi_rhs_parallel.restype = ctypes.c_int

    lib.iem_fd_jacobian_parallel.argtypes = [
        _RHS_CB_TYPE,
        _C_DOUBLE_P,
        ctypes.c_size_t,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_size_t,
        _C_DOUBLE_P,
    ]
    lib.iem_fd_jacobian_parallel.restype = ctypes.c_int

    return lib


_LIB = _load_rust_library()

# ---------------------------------------------------------------------------
# Internal marshaling and error-handling helpers
# ---------------------------------------------------------------------------


def _check_status(
    status: int,
    context: str,
    callback_err: list[BaseException | None] | None = None,
) -> None:
    """Translate a Rust C-ABI status code into a descriptive Python exception."""
    if status == _STATUS_OK:
        return
    if status == _STATUS_CALLBACK_ERROR and callback_err and callback_err[0] is not None:
        raise callback_err[0]
    if status == _STATUS_INVALID_ARG:
        raise ValueError(f"{context}: invalid argument or matrix/state dimensions.")
    if status == _STATUS_SINGULAR:
        raise np.linalg.LinAlgError(f"{context}: matrix is singular or numerically singular.")
    if status == _STATUS_DEFECTIVE:
        raise np.linalg.LinAlgError(
            f"{context}: matrix is defective (eigenvectors are linearly dependent) "
            "and cannot be diagonalized."
        )
    if status == _STATUS_NO_CONVERGENCE:
        raise RuntimeError(f"{context}: iterative solver did not converge.")
    if status == _STATUS_LAPACK_ERROR:
        raise RuntimeError(f"{context}: LAPACKE backend reported an internal error.")
    raise RuntimeError(f"{context}: Rust backend failed with status code {status}.")


def _validate_2d_shape(shape: tuple[int, ...], *, require_square: bool = False) -> tuple[int, int]:
    if len(shape) != 2:
        raise ValueError(f"Expected a 2D matrix, got shape {shape}.")
    nrows, ncols = shape
    if nrows == 0 or ncols == 0:
        raise ValueError(f"Matrix must be non-empty, got shape {shape}.")
    if require_square and nrows != ncols:
        raise ValueError(f"Expected a square matrix, got shape {shape}.")
    return nrows, ncols


def _as_contiguous_2d(matrix: MatrixLike, *, require_square: bool = False) -> NDArray:
    """Convert dense or sparse input into a C-contiguous float64 or complex128 2D array."""
    dtype = np.complex128 if np.iscomplexobj(matrix) else np.float64
    if scipy_sparse.issparse(matrix):
        _validate_2d_shape(matrix.shape, require_square=require_square)
        return np.ascontiguousarray(matrix.toarray(), dtype=dtype)
    arr = np.ascontiguousarray(matrix, dtype=dtype)
    _validate_2d_shape(arr.shape, require_square=require_square)
    return arr


def _as_csr_buffers(
    matrix: MatrixLike,
    *,
    require_square: bool = False,
) -> tuple[int, int, NDArray, NDArray, NDArray[np.float64]]:
    """Convert a real 2D dense or sparse matrix into contiguous CSR buffers for Rust."""
    if np.iscomplexobj(matrix):
        raise ValueError("Sparse Rust routines currently support real (float64) matrices.")
    if scipy_sparse.issparse(matrix):
        nrows, ncols = _validate_2d_shape(matrix.shape, require_square=require_square)
        csr = scipy_sparse.csr_matrix(matrix, dtype=np.float64)
    else:
        arr = _as_contiguous_2d(matrix, require_square=require_square)
        nrows, ncols = arr.shape
        csr = scipy_sparse.csr_matrix(arr, dtype=np.float64)
    indptr = np.ascontiguousarray(csr.indptr, dtype=_USIZE_DTYPE)
    indices = np.ascontiguousarray(csr.indices, dtype=_USIZE_DTYPE)
    data = np.ascontiguousarray(csr.data, dtype=np.float64)
    return nrows, ncols, indptr, indices, data


def _ptr_usize(arr: NDArray) -> _C_SIZE_T_P:
    if arr.size == 0:
        return ctypes.cast(0, _C_SIZE_T_P)
    return arr.ctypes.data_as(_C_SIZE_T_P)


def _ptr_f64(arr: NDArray[np.float64]) -> _C_DOUBLE_P:
    if arr.size == 0:
        return ctypes.cast(0, _C_DOUBLE_P)
    return arr.ctypes.data_as(_C_DOUBLE_P)


def _as_state_f64(state: StateLike) -> tuple[NDArray[np.float64], tuple[int, ...], bool]:
    if np.iscomplexobj(state):
        raise ValueError("ODE/ODE-PDE Rust routines expect real float64 states.")
    arr = np.asarray(state, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("State y must be non-empty.")
    return np.ascontiguousarray(arr.ravel(), dtype=np.float64), arr.shape, arr.ndim == 0


def _restore_state(flat: NDArray[np.float64], shape: tuple[int, ...], *, is_scalar: bool) -> StateLike:
    if is_scalar:
        return float(flat[0])
    return flat.reshape(shape).copy()


def _make_rhs_callback(
    rhs: RHSFunc,
    state_shape: tuple[int, ...],
    *,
    is_scalar: bool,
    err_box: list[BaseException | None],
) -> _RHS_CB_TYPE:
    """Build a C-ABI callback wrapper around a Python ``f(y, t)`` function."""

    def _cb(y_ptr: _C_DOUBLE_P, t: float, dy_ptr: _C_DOUBLE_P, n: int) -> int:
        try:
            y_view = np.ctypeslib.as_array(y_ptr, shape=(n,))
            arg = float(y_view[0]) if is_scalar else y_view.reshape(state_shape).copy()
            raw = np.asarray(rhs(arg, float(t)), dtype=np.float64)
            if raw.shape != state_shape:
                raise ValueError(f"RHS returned shape {raw.shape}, expected {state_shape}.")
            dy_view = np.ctypeslib.as_array(dy_ptr, shape=(n,))
            dy_view[:] = raw.ravel()
            return _STATUS_OK
        except BaseException as exc:  # pragma: no cover - propagated via _check_status
            err_box[0] = exc
            return _STATUS_CALLBACK_ERROR

    return _RHS_CB_TYPE(_cb)


def _make_jac_callback(
    jacobian: JacobianFunc,
    state_shape: tuple[int, ...],
    *,
    is_scalar: bool,
    err_box: list[BaseException | None],
) -> _JAC_CB_TYPE:
    """Build a C-ABI callback wrapper around a Python ``J(y, t)`` Jacobian function."""

    def _cb(y_ptr: _C_DOUBLE_P, t: float, jac_ptr: _C_DOUBLE_P, n: int) -> int:
        try:
            y_view = np.ctypeslib.as_array(y_ptr, shape=(n,))
            arg = float(y_view[0]) if is_scalar else y_view.reshape(state_shape).copy()
            raw = jacobian(arg, float(t))
            if scipy_sparse.issparse(raw):
                jac_arr = np.asarray(raw.toarray(), dtype=np.float64)
            else:
                jac_arr = np.asarray(raw, dtype=np.float64)
            if is_scalar and jac_arr.ndim == 0:
                jac_arr = jac_arr.reshape((1, 1))
            if jac_arr.shape != (n, n):
                raise ValueError(f"Jacobian returned shape {jac_arr.shape}, expected {(n, n)}.")
            jac_view = np.ctypeslib.as_array(jac_ptr, shape=(n * n,))
            jac_view[:] = np.ascontiguousarray(jac_arr, dtype=np.float64).ravel()
            return _STATUS_OK
        except BaseException as exc:  # pragma: no cover - propagated via _check_status
            err_box[0] = exc
            return _STATUS_CALLBACK_ERROR

    return _JAC_CB_TYPE(_cb)


def _resolve_method_code(method: str) -> int:
    key = method.strip().lower()
    if key not in _METHOD_CODES:
        valid = ", ".join(sorted(_METHOD_CODES))
        raise ValueError(f"Unknown ODE method {method!r}. Expected one of: {valid}.")
    return _METHOD_CODES[key]


def _query_time_grid_len(t_span: tuple[float, float], dt: float) -> tuple[float, float, int]:
    if len(t_span) != 2:
        raise ValueError(f"t_span must be a (t_start, t_end) pair, got {t_span}.")
    t_start, t_end = float(t_span[0]), float(t_span[1])
    n_points = ctypes.c_size_t(0)
    status = _LIB.iem_time_grid_len(t_start, t_end, float(dt), ctypes.byref(n_points))
    _check_status(status, "time grid validation")
    return t_start, t_end, int(n_points.value)


# ---------------------------------------------------------------------------
# Core linear algebra wrappers (NUMERICAL_METHODS.md: Functions 1-5)
# ---------------------------------------------------------------------------


def calculate_sparsity(
    matrix: MatrixLike,
    zero_tol: float = DEFAULT_ZERO_TOL,
    threshold: float = DEFAULT_SPARSITY_THRESHOLD,
) -> SparsityResult:
    """Check whether a 2D matrix is sparse using the Rust core."""
    metrics = _CSparsityMetrics()
    if scipy_sparse.issparse(matrix) and not np.iscomplexobj(matrix):
        nrows, ncols, indptr, indices, data = _as_csr_buffers(matrix)
        status = _LIB.iem_sparsity_csr_f64(
            nrows,
            ncols,
            _ptr_usize(indptr),
            _ptr_usize(indices),
            _ptr_f64(data),
            data.size,
            float(zero_tol),
            float(threshold),
            ctypes.byref(metrics),
        )
    else:
        arr = _as_contiguous_2d(matrix)
        nrows, ncols = arr.shape
        if np.iscomplexobj(arr):
            status = _LIB.iem_sparsity_dense_c64(
                arr.ctypes.data_as(ctypes.c_void_p),
                nrows,
                ncols,
                float(zero_tol),
                float(threshold),
                ctypes.byref(metrics),
            )
        else:
            status = _LIB.iem_sparsity_dense_f64(
                _ptr_f64(arr),
                nrows,
                ncols,
                float(zero_tol),
                float(threshold),
                ctypes.byref(metrics),
            )

    _check_status(status, "calculate_sparsity")
    return SparsityResult(
        is_sparse=bool(metrics.is_sparse),
        sparsity_ratio=float(metrics.sparsity_ratio),
        density=float(metrics.density),
        nnz=int(metrics.nnz),
        total_elements=int(metrics.total_elements),
    )


def compute_svd(matrix: MatrixLike, full_matrices: bool = True) -> SVDResult:
    """Compute SVD ``A = U @ diag(s) @ Vh`` via Rust LAPACKE (``dgesdd``/``zgesdd``)."""
    arr = _as_contiguous_2d(matrix, require_square=False)
    m, n = arr.shape
    k = min(m, n)
    u_cols = m if full_matrices else k
    vh_rows = n if full_matrices else k
    s = np.empty(k, dtype=np.float64)

    if np.iscomplexobj(arr):
        u = np.empty((m, u_cols), dtype=np.complex128)
        vh = np.empty((vh_rows, n), dtype=np.complex128)
        status = _LIB.iem_svd_c64(
            arr.ctypes.data_as(ctypes.c_void_p),
            m,
            n,
            int(bool(full_matrices)),
            u.ctypes.data_as(ctypes.c_void_p),
            _ptr_f64(s),
            vh.ctypes.data_as(ctypes.c_void_p),
        )
    else:
        u = np.empty((m, u_cols), dtype=np.float64)
        vh = np.empty((vh_rows, n), dtype=np.float64)
        status = _LIB.iem_svd_f64(
            _ptr_f64(arr),
            m,
            n,
            int(bool(full_matrices)),
            _ptr_f64(u),
            _ptr_f64(s),
            _ptr_f64(vh),
        )

    _check_status(status, "compute_svd")
    return SVDResult(u=u, singular_values=s, vh=vh)


def invert_dense_matrix(
    matrix: MatrixLike,
    singular_tol: float = DEFAULT_SINGULAR_TOL,
) -> NDArray:
    """Invert a non-singular dense square matrix via Rust LAPACKE (``getrf``/``getri``)."""
    arr = _as_contiguous_2d(matrix, require_square=True)
    n = arr.shape[0]

    if np.iscomplexobj(arr):
        inv_arr = np.empty((n, n), dtype=np.complex128)
        status = _LIB.iem_invert_dense_c64(
            arr.ctypes.data_as(ctypes.c_void_p),
            n,
            float(singular_tol),
            inv_arr.ctypes.data_as(ctypes.c_void_p),
        )
    else:
        inv_arr = np.empty((n, n), dtype=np.float64)
        status = _LIB.iem_invert_dense_f64(
            _ptr_f64(arr),
            n,
            float(singular_tol),
            _ptr_f64(inv_arr),
        )

    _check_status(status, "invert_dense_matrix")
    return inv_arr


def invert_sparse_matrix(
    matrix: MatrixLike,
    singular_tol: float = DEFAULT_SINGULAR_TOL,
    zero_tol: float = 0.0,
    num_threads: int = 0,
) -> scipy_sparse.csc_matrix:
    """Invert a non-singular sparse square matrix via Rust SparseLU + multicore solves."""
    n, _, indptr, indices, data = _as_csr_buffers(matrix, require_square=True)
    out = _CCsrMatrixOut()
    status = _LIB.iem_invert_sparse_csr_f64(
        n,
        _ptr_usize(indptr),
        _ptr_usize(indices),
        _ptr_f64(data),
        data.size,
        float(singular_tol),
        float(zero_tol),
        int(num_threads),
        ctypes.byref(out),
    )
    try:
        _check_status(status, "invert_sparse_matrix")
        out_indptr = np.ctypeslib.as_array(out.indptr, shape=(out.nrows + 1,)).copy()
        if out.nnz > 0:
            out_indices = np.ctypeslib.as_array(out.indices, shape=(out.nnz,)).copy()
            out_data = np.ctypeslib.as_array(out.data, shape=(out.nnz,)).copy()
        else:
            out_indices = np.empty(0, dtype=_USIZE_DTYPE)
            out_data = np.empty(0, dtype=np.float64)
    finally:
        _LIB.iem_free_csr_f64(ctypes.byref(out))

    csr = scipy_sparse.csr_matrix(
        (out_data, out_indices.astype(np.int64), out_indptr.astype(np.int64)),
        shape=(n, n),
    )
    return csr.tocsc()


def invert_matrix(
    matrix: MatrixLike,
    zero_tol: float = DEFAULT_ZERO_TOL,
    sparsity_threshold: float = DEFAULT_SPARSITY_THRESHOLD,
    singular_tol: float = DEFAULT_SINGULAR_TOL,
    num_threads: int = 0,
) -> Union[NDArray, scipy_sparse.csc_matrix]:
    """Invert a square matrix by dispatching via Rust ``calculate_sparsity``."""
    if not np.iscomplexobj(matrix) and calculate_sparsity(
        matrix, zero_tol=zero_tol, threshold=sparsity_threshold
    ).is_sparse:
        return invert_sparse_matrix(
            matrix,
            singular_tol=singular_tol,
            zero_tol=0.0,
            num_threads=num_threads,
        )
    return invert_dense_matrix(matrix, singular_tol=singular_tol)


def diagonalize_matrix(
    matrix: MatrixLike,
    singular_tol: float = DEFAULT_SINGULAR_TOL,
) -> DiagonalizationResult:
    """Compute ``A = P @ D @ P^{-1}`` via Rust LAPACKE (``dgeev``/``zgeev`` + dense inv)."""
    arr = _as_contiguous_2d(matrix, require_square=True)
    n = arr.shape[0]
    eigvals = np.empty(n, dtype=np.complex128)
    eigvecs = np.empty((n, n), dtype=np.complex128)
    eigvecs_inv = np.empty((n, n), dtype=np.complex128)

    if np.iscomplexobj(arr):
        status = _LIB.iem_diagonalize_c64(
            arr.ctypes.data_as(ctypes.c_void_p),
            n,
            float(singular_tol),
            eigvals.ctypes.data_as(ctypes.c_void_p),
            eigvecs.ctypes.data_as(ctypes.c_void_p),
            eigvecs_inv.ctypes.data_as(ctypes.c_void_p),
        )
    else:
        status = _LIB.iem_diagonalize_f64(
            _ptr_f64(arr),
            n,
            float(singular_tol),
            eigvals.ctypes.data_as(ctypes.c_void_p),
            eigvecs.ctypes.data_as(ctypes.c_void_p),
            eigvecs_inv.ctypes.data_as(ctypes.c_void_p),
        )

    _check_status(status, "diagonalize_matrix")
    return DiagonalizationResult(
        eigenvalues=eigvals,
        diagonal=np.diag(eigvals),
        eigenvectors=eigvecs,
        eigenvectors_inv=eigvecs_inv,
    )


# ---------------------------------------------------------------------------
# Core single-step ODE wrappers (NUMERICAL_METHODS.md: Functions 6-9)
# ---------------------------------------------------------------------------


def explicit_euler_step(rhs: RHSFunc, y: StateLike, t: float, dt: float) -> StateLike:
    """Advance ``dy/dt = f(y, t)`` by one explicit Euler step in Rust."""
    y_flat, shape, is_scalar = _as_state_f64(y)
    y_out = np.empty_like(y_flat)
    err_box: list[BaseException | None] = [None]
    rhs_cb = _make_rhs_callback(rhs, shape, is_scalar=is_scalar, err_box=err_box)

    status = _LIB.iem_explicit_euler_step(
        rhs_cb,
        _ptr_f64(y_flat),
        y_flat.size,
        float(t),
        float(dt),
        _ptr_f64(y_out),
    )
    _check_status(status, "explicit_euler_step", err_box)
    return _restore_state(y_out, shape, is_scalar=is_scalar)


def midpoint_step(rhs: RHSFunc, y: StateLike, t: float, dt: float) -> StateLike:
    """Advance ``dy/dt = f(y, t)`` by one explicit midpoint (RK2) step in Rust."""
    y_flat, shape, is_scalar = _as_state_f64(y)
    y_out = np.empty_like(y_flat)
    err_box: list[BaseException | None] = [None]
    rhs_cb = _make_rhs_callback(rhs, shape, is_scalar=is_scalar, err_box=err_box)

    status = _LIB.iem_midpoint_step(
        rhs_cb,
        _ptr_f64(y_flat),
        y_flat.size,
        float(t),
        float(dt),
        _ptr_f64(y_out),
    )
    _check_status(status, "midpoint_step", err_box)
    return _restore_state(y_out, shape, is_scalar=is_scalar)


def rk4_step(rhs: RHSFunc, y: StateLike, t: float, dt: float) -> StateLike:
    """Advance ``dy/dt = f(y, t)`` by one classical RK4 step in Rust."""
    y_flat, shape, is_scalar = _as_state_f64(y)
    y_out = np.empty_like(y_flat)
    err_box: list[BaseException | None] = [None]
    rhs_cb = _make_rhs_callback(rhs, shape, is_scalar=is_scalar, err_box=err_box)

    status = _LIB.iem_rk4_step(
        rhs_cb,
        _ptr_f64(y_flat),
        y_flat.size,
        float(t),
        float(dt),
        _ptr_f64(y_out),
    )
    _check_status(status, "rk4_step", err_box)
    return _restore_state(y_out, shape, is_scalar=is_scalar)


def implicit_euler_step(
    rhs: RHSFunc,
    y: StateLike,
    t: float,
    dt: float,
    jacobian: JacobianFunc | None = None,
    tol: float = DEFAULT_IMPLICIT_TOL,
    max_iter: int = DEFAULT_IMPLICIT_MAX_ITER,
    fd_eps: float = DEFAULT_FD_EPS,
) -> StateLike:
    """Advance ``dy/dt = f(y, t)`` by one implicit (backward) Euler step in Rust."""
    y_flat, shape, is_scalar = _as_state_f64(y)
    y_out = np.empty_like(y_flat)
    err_box: list[BaseException | None] = [None]
    rhs_cb = _make_rhs_callback(rhs, shape, is_scalar=is_scalar, err_box=err_box)
    jac_cb = (
        _make_jac_callback(jacobian, shape, is_scalar=is_scalar, err_box=err_box)
        if jacobian is not None
        else _NULL_JAC_CB
    )

    status = _LIB.iem_implicit_euler_step(
        rhs_cb,
        jac_cb,
        _ptr_f64(y_flat),
        y_flat.size,
        float(t),
        float(dt),
        float(tol),
        int(max_iter),
        float(fd_eps),
        _ptr_f64(y_out),
    )
    _check_status(status, "implicit_euler_step", err_box)
    return _restore_state(y_out, shape, is_scalar=is_scalar)


# ---------------------------------------------------------------------------
# Core ODE and ODE-PDE solver wrappers (NUMERICAL_METHODS.md: Functions 10-11)
# ---------------------------------------------------------------------------


def solve_ode(
    rhs: RHSFunc,
    y0: StateLike,
    t_span: tuple[float, float],
    dt: float,
    method: str = "rk4",
    jacobian: JacobianFunc | None = None,
    implicit_tol: float = DEFAULT_IMPLICIT_TOL,
    implicit_max_iter: int = DEFAULT_IMPLICIT_MAX_ITER,
    fd_eps: float = DEFAULT_FD_EPS,
) -> ODESolution:
    """Solve scalar or multivariate ``dy/dt = f(y, t)`` over ``t_span`` in Rust."""
    method_code = _resolve_method_code(method)
    t_start, t_end, n_points = _query_time_grid_len(t_span, dt)
    y0_flat, shape, is_scalar = _as_state_f64(y0)
    n = y0_flat.size

    t_out = np.empty(n_points, dtype=np.float64)
    y_out = np.empty((n_points, n), dtype=np.float64)
    err_box: list[BaseException | None] = [None]
    rhs_cb = _make_rhs_callback(rhs, shape, is_scalar=is_scalar, err_box=err_box)
    jac_cb = (
        _make_jac_callback(jacobian, shape, is_scalar=is_scalar, err_box=err_box)
        if jacobian is not None
        else _NULL_JAC_CB
    )

    status = _LIB.iem_solve_ode(
        rhs_cb,
        jac_cb,
        _ptr_f64(y0_flat),
        n,
        t_start,
        t_end,
        float(dt),
        method_code,
        float(implicit_tol),
        int(implicit_max_iter),
        float(fd_eps),
        n_points,
        _ptr_f64(t_out),
        _ptr_f64(y_out),
    )
    _check_status(status, "solve_ode", err_box)
    y_shaped = y_out[:, 0] if is_scalar else y_out.reshape((n_points, *shape))
    return ODESolution(t=t_out, y=y_shaped)


def solve_ode_pde(
    spatial_operator: SpatialOperator,
    rhs: RHSFunc | None,
    y0: StateLike,
    t_span: tuple[float, float],
    dt: float,
    method: str = "rk4",
    jacobian: JacobianFunc | None = None,
    operator_jacobian: JacobianFunc | None = None,
    implicit_tol: float = DEFAULT_IMPLICIT_TOL,
    implicit_max_iter: int = DEFAULT_IMPLICIT_MAX_ITER,
    fd_eps: float = DEFAULT_FD_EPS,
    num_threads: int = 0,
) -> ODESolution:
    """Solve semi-discrete ODE-PDE ``dy/dt + L(y, t) = f(y, t)`` in Rust.

    When ``spatial_operator`` is a matrix (dense or sparse), execution goes
    through ``iem_solve_ode_pde_csr``; if ``rhs is None``, the entire time loop
    runs natively in Rust with zero Python callbacks (and reuses a single
    ``SparseLU`` factorization for ``method='implicit_euler'``).
    """
    if callable(spatial_operator):
        def _combined_rhs(state: StateLike, t: float) -> StateLike:
            op_val = np.asarray(spatial_operator(state, t), dtype=np.float64)
            if rhs is None:
                return float(-op_val) if op_val.ndim == 0 else -op_val
            f_val = np.asarray(rhs(state, t), dtype=np.float64)
            diff = f_val - op_val
            return float(diff) if diff.ndim == 0 else diff

        combined_jac: JacobianFunc | None = None
        if rhs is None and operator_jacobian is not None:
            def combined_jac(state: StateLike, t: float) -> MatrixLike | float:
                j_l = operator_jacobian(state, t)
                return -j_l
        elif rhs is not None and jacobian is not None and operator_jacobian is not None:
            def combined_jac(state: StateLike, t: float) -> MatrixLike | float:
                j_f = jacobian(state, t)
                j_l = operator_jacobian(state, t)
                if scipy_sparse.issparse(j_f) and scipy_sparse.issparse(j_l):
                    return j_f.tocsc() - j_l.tocsc()
                j_f_arr = j_f.toarray() if scipy_sparse.issparse(j_f) else np.asarray(j_f)
                j_l_arr = j_l.toarray() if scipy_sparse.issparse(j_l) else np.asarray(j_l)
                return np.asarray(j_f_arr - j_l_arr)

        return solve_ode(
            rhs=_combined_rhs,
            y0=y0,
            t_span=t_span,
            dt=dt,
            method=method,
            jacobian=combined_jac,
            implicit_tol=implicit_tol,
            implicit_max_iter=implicit_max_iter,
            fd_eps=fd_eps,
        )

    if operator_jacobian is not None:
        raise ValueError(
            "operator_jacobian should not be provided when spatial_operator is a matrix."
        )

    method_code = _resolve_method_code(method)
    t_start, t_end, n_points = _query_time_grid_len(t_span, dt)
    y0_flat, shape, is_scalar = _as_state_f64(y0)
    n, _, indptr, indices, data = _as_csr_buffers(spatial_operator, require_square=True)
    if n != y0_flat.size:
        raise ValueError(
            f"spatial_operator shape {(n, n)} does not match state size {y0_flat.size}."
        )

    t_out = np.empty(n_points, dtype=np.float64)
    y_out = np.empty((n_points, n), dtype=np.float64)
    err_box: list[BaseException | None] = [None]
    rhs_cb = (
        _make_rhs_callback(rhs, shape, is_scalar=is_scalar, err_box=err_box)
        if rhs is not None
        else _NULL_RHS_CB
    )
    jac_cb = (
        _make_jac_callback(jacobian, shape, is_scalar=is_scalar, err_box=err_box)
        if jacobian is not None
        else _NULL_JAC_CB
    )

    status = _LIB.iem_solve_ode_pde_csr(
        n,
        _ptr_usize(indptr),
        _ptr_usize(indices),
        _ptr_f64(data),
        data.size,
        rhs_cb,
        jac_cb,
        _ptr_f64(y0_flat),
        t_start,
        t_end,
        float(dt),
        method_code,
        float(implicit_tol),
        int(implicit_max_iter),
        float(fd_eps),
        int(num_threads),
        n_points,
        _ptr_f64(t_out),
        _ptr_f64(y_out),
    )
    _check_status(status, "solve_ode_pde", err_box)
    y_shaped = y_out[:, 0] if is_scalar else y_out.reshape((n_points, *shape))
    return ODESolution(t=t_out, y=y_shaped)


# ---------------------------------------------------------------------------
# HPC / Multicore wrappers (iem/numerical_methods_hpc.rs)
# ---------------------------------------------------------------------------


def parallel_sparse_matvec(
    matrix: MatrixLike,
    x: ArrayLike,
    num_threads: int = 0,
) -> NDArray[np.float64]:
    """Compute ``y = A @ x`` using multicore Rust CSR SpMV (``std::thread``)."""
    nrows, ncols, indptr, indices, data = _as_csr_buffers(matrix, require_square=False)
    x_arr = np.ascontiguousarray(x, dtype=np.float64)
    if x_arr.ndim != 1 or x_arr.shape[0] != ncols:
        raise ValueError(f"Expected 1D vector x of length {ncols}, got shape {x_arr.shape}.")
    y_out = np.empty(nrows, dtype=np.float64)

    status = _LIB.iem_csr_matvec_parallel(
        nrows,
        ncols,
        _ptr_usize(indptr),
        _ptr_usize(indices),
        _ptr_f64(data),
        data.size,
        _ptr_f64(x_arr),
        _ptr_f64(y_out),
        int(num_threads),
    )
    _check_status(status, "parallel_sparse_matvec")
    return y_out


def parallel_sparse_solve_cg(
    matrix: MatrixLike,
    b: ArrayLike,
    x0: ArrayLike | None = None,
    tol: float = DEFAULT_KRYLOV_TOL,
    max_iter: int = DEFAULT_KRYLOV_MAX_ITER,
    num_threads: int = 0,
) -> KrylovSolution:
    """Solve SPD sparse ``A x = b`` via multicore Jacobi-preconditioned CG in Rust."""
    n, _, indptr, indices, data = _as_csr_buffers(matrix, require_square=True)
    b_arr = np.ascontiguousarray(b, dtype=np.float64)
    if b_arr.ndim != 1 or b_arr.shape[0] != n:
        raise ValueError(f"Expected 1D vector b of length {n}, got shape {b_arr.shape}.")
    if x0 is None:
        x_arr = np.zeros(n, dtype=np.float64)
    else:
        x_arr = np.ascontiguousarray(x0, dtype=np.float64).copy()
        if x_arr.ndim != 1 or x_arr.shape[0] != n:
            raise ValueError(f"Expected 1D vector x0 of length {n}, got shape {x_arr.shape}.")

    iters = ctypes.c_size_t(0)
    status = _LIB.iem_csr_solve_cg_parallel(
        n,
        _ptr_usize(indptr),
        _ptr_usize(indices),
        _ptr_f64(data),
        data.size,
        _ptr_f64(b_arr),
        _ptr_f64(x_arr),
        float(tol),
        int(max_iter),
        int(num_threads),
        ctypes.byref(iters),
    )
    _check_status(status, "parallel_sparse_solve_cg")
    return KrylovSolution(x=x_arr, iterations=int(iters.value))


def parallel_sparse_solve_bicgstab(
    matrix: MatrixLike,
    b: ArrayLike,
    x0: ArrayLike | None = None,
    tol: float = DEFAULT_KRYLOV_TOL,
    max_iter: int = DEFAULT_KRYLOV_MAX_ITER,
    num_threads: int = 0,
) -> KrylovSolution:
    """Solve general sparse ``A x = b`` via multicore Jacobi-preconditioned BiCGSTAB in Rust."""
    n, _, indptr, indices, data = _as_csr_buffers(matrix, require_square=True)
    b_arr = np.ascontiguousarray(b, dtype=np.float64)
    if b_arr.ndim != 1 or b_arr.shape[0] != n:
        raise ValueError(f"Expected 1D vector b of length {n}, got shape {b_arr.shape}.")
    if x0 is None:
        x_arr = np.zeros(n, dtype=np.float64)
    else:
        x_arr = np.ascontiguousarray(x0, dtype=np.float64).copy()
        if x_arr.ndim != 1 or x_arr.shape[0] != n:
            raise ValueError(f"Expected 1D vector x0 of length {n}, got shape {x_arr.shape}.")

    iters = ctypes.c_size_t(0)
    status = _LIB.iem_csr_solve_bicgstab_parallel(
        n,
        _ptr_usize(indptr),
        _ptr_usize(indices),
        _ptr_f64(data),
        data.size,
        _ptr_f64(b_arr),
        _ptr_f64(x_arr),
        float(tol),
        int(max_iter),
        int(num_threads),
        ctypes.byref(iters),
    )
    _check_status(status, "parallel_sparse_solve_bicgstab")
    return KrylovSolution(x=x_arr, iterations=int(iters.value))


def parallel_sparse_lu_solve(
    matrix: MatrixLike,
    rhs_matrix: ArrayLike,
    singular_tol: float = DEFAULT_SINGULAR_TOL,
    num_threads: int = 0,
) -> NDArray[np.float64]:
    """Factorize sparse ``A`` once with Rust ``SparseLU`` and solve ``A X = B`` in parallel."""
    n, _, indptr, indices, data = _as_csr_buffers(matrix, require_square=True)
    b_raw = np.asarray(rhs_matrix, dtype=np.float64)
    is_1d = b_raw.ndim == 1
    if is_1d:
        if b_raw.shape[0] != n:
            raise ValueError(f"Expected rhs vector of length {n}, got shape {b_raw.shape}.")
        b_col_major = np.ascontiguousarray(b_raw, dtype=np.float64).reshape((1, n))
        nrhs = 1
    elif b_raw.ndim == 2:
        if b_raw.shape[0] != n:
            raise ValueError(f"Expected rhs matrix with {n} rows, got shape {b_raw.shape}.")
        nrhs = b_raw.shape[1]
        if nrhs == 0:
            raise ValueError("rhs_matrix must have at least one column.")
        b_col_major = np.ascontiguousarray(b_raw.T, dtype=np.float64)
    else:
        raise ValueError(f"Expected 1D or 2D rhs_matrix, got shape {b_raw.shape}.")

    x_col_major = np.empty((nrhs, n), dtype=np.float64)
    status = _LIB.iem_csr_lu_solve_multi_rhs_parallel(
        n,
        _ptr_usize(indptr),
        _ptr_usize(indices),
        _ptr_f64(data),
        data.size,
        _ptr_f64(b_col_major),
        nrhs,
        float(singular_tol),
        int(num_threads),
        _ptr_f64(x_col_major),
    )
    _check_status(status, "parallel_sparse_lu_solve")
    return x_col_major[0] if is_1d else np.ascontiguousarray(x_col_major.T)


def parallel_solve_ode_pde_batch(
    spatial_operator: MatrixLike,
    y0_batch: ArrayLike,
    t_span: tuple[float, float],
    dt: float,
    method: str = "implicit_euler",
    num_threads: int = 0,
) -> ODESolution:
    """Solve a batch of homogeneous ODE-PDE trajectories ``dy/dt + L y = 0`` in parallel.

    Parameters
    ----------
    spatial_operator : 2D array_like or scipy.sparse matrix/array
        Square operator matrix ``L`` of shape ``(N, N)``.
    y0_batch : array_like of shape ``(batch_size, N)``
        Batch of initial states evolved concurrently across Rust worker threads.
    t_span : tuple of (float, float)
        Integration interval ``(t_start, t_end)`` [s].
    dt : float
        Positive step size ``Delta t > 0`` [s].
    method : {'explicit_euler', 'implicit_euler', 'midpoint', 'rk4'}, optional
        Time-integration scheme (default: ``'implicit_euler'``).
    num_threads : int, optional
        Number of Rust worker threads (``0`` uses all available CPU cores).

    Returns
    -------
    ODESolution
        Named tuple ``(t, y)`` where ``t`` has shape ``(n_points,)`` and ``y``
        has shape ``(batch_size, n_points, N)``.
    """
    method_code = _resolve_method_code(method)
    t_start, t_end, n_points = _query_time_grid_len(t_span, dt)
    n, _, indptr, indices, data = _as_csr_buffers(spatial_operator, require_square=True)

    y0_arr = np.ascontiguousarray(y0_batch, dtype=np.float64)
    if y0_arr.ndim != 2 or y0_arr.shape[1] != n or y0_arr.shape[0] == 0:
        raise ValueError(
            f"Expected y0_batch of shape (batch_size, {n}) with batch_size >= 1, "
            f"got {y0_arr.shape}."
        )
    batch_size = y0_arr.shape[0]

    t_out = np.empty(n_points, dtype=np.float64)
    y_out = np.empty((batch_size, n_points, n), dtype=np.float64)
    status = _LIB.iem_solve_ode_pde_batch_csr_parallel(
        n,
        _ptr_usize(indptr),
        _ptr_usize(indices),
        _ptr_f64(data),
        data.size,
        _ptr_f64(y0_arr),
        batch_size,
        t_start,
        t_end,
        float(dt),
        method_code,
        int(num_threads),
        n_points,
        _ptr_f64(t_out),
        _ptr_f64(y_out),
    )
    _check_status(status, "parallel_solve_ode_pde_batch")
    return ODESolution(t=t_out, y=y_out)


def parallel_fd_jacobian(
    rhs: RHSFunc,
    y: StateLike,
    t: float,
    fd_eps: float = DEFAULT_FD_EPS,
    num_threads: int = 1,
) -> NDArray[np.float64]:
    """Estimate ``df/dy(y, t)`` via forward finite differences in Rust.

    Defaults to ``num_threads=1`` for Python callbacks; pass ``num_threads=0``
    or ``num_threads > 1`` to fan out column perturbations across Rust threads
    (useful when ``rhs`` releases the GIL or delegates to native code).
    """
    y_flat, shape, is_scalar = _as_state_f64(y)
    n = y_flat.size
    jac_out = np.empty((n, n), dtype=np.float64)
    err_box: list[BaseException | None] = [None]
    rhs_cb = _make_rhs_callback(rhs, shape, is_scalar=is_scalar, err_box=err_box)

    status = _LIB.iem_fd_jacobian_parallel(
        rhs_cb,
        _ptr_f64(y_flat),
        n,
        float(t),
        float(fd_eps),
        int(num_threads),
        _ptr_f64(jac_out),
    )
    _check_status(status, "parallel_fd_jacobian", err_box)
    return jac_out
