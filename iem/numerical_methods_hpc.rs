//! Core and HPC/multicore numerical methods for the Integrated Etching Model (IEM).
//!
//! This Rust library implements every numerical method specified in
//! `iem/NUMERICAL_METHODS.md` and `iem/NUMERICAL_METHODS_HPC.md`, organized in
//! composable layers with internal reuse:
//!
//! 1. Dense & sparse linear algebra (LAPACKE SVD, dense LU inverse, eigenvalue
//!    diagonalization; exact partial-pivoting `SparseLU`; multicore CSR SpMV,
//!    Jacobi-preconditioned CG & BiCGSTAB) and ODE / semi-discrete ODE-PDE
//!    integrators (Explicit/Implicit Euler, Midpoint, RK4, batched ODE-PDE).
//! 2. Primitive matrix transformations (dense matmul, transpose, 3D Rodrigues
//!    rotation, 4x4 affine matrices, parallel affine point transforms, pairwise
//!    distance matrices with optional periodic boundaries).
//! 3. Primitive graph and spatial tree algorithms on CSR graphs (BFS, iterative
//!    DFS with preorder/postorder, connected components, Dijkstra shortest paths,
//!    spatial cell-list radius neighbor graph, and 3D octree graph with
//!    postorder-DFS multipole aggregation).
//! 4. Particle-based interaction and trajectory methods built on layers 1-3
//!    (exact Direct N-body, Barnes-Hut octree with monopole/dipole/quadrupole
//!    expansion for signed charges, Cell-List short-range Yukawa/Lennard-Jones/
//!    soft-Coulomb, 3D Cloud-in-Cell Particle-Mesh / PIC reusing CG Poisson
//!    solve, Boris Lorentz pusher reusing 3D rotation, and Velocity Verlet).
//!
//! External native dependency: system LAPACKE (`liblapacke`, linked via
//! `#[link(name = "lapacke")]`).
//!
//! Build command:
//! ```bash
//! rustc --edition=2021 --crate-type=cdylib -O iem/numerical_methods_hpc.rs \
//!     -o iem/libnumerical_methods_hpc.so
//! ```

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::convert::TryFrom;
use std::f64::consts::PI;
use std::ffi::{c_char, c_int};
use std::ptr;
use std::slice;
use std::thread;

// ---------------------------------------------------------------------------
// Module-level constants and status codes
// ---------------------------------------------------------------------------

pub const DEFAULT_ZERO_TOL: f64 = 1e-12;
pub const DEFAULT_SPARSITY_THRESHOLD: f64 = 0.5;
pub const DEFAULT_SINGULAR_TOL: f64 = 1e-12;
pub const DEFAULT_IMPLICIT_TOL: f64 = 1e-10;
pub const DEFAULT_IMPLICIT_MAX_ITER: usize = 50;
pub const DEFAULT_FD_EPS: f64 = 1e-7;
pub const DEFAULT_KRYLOV_TOL: f64 = 1e-10;
pub const DEFAULT_KRYLOV_MAX_ITER: usize = 1000;

const SPARSE_SOLVE_MIN_DIM: usize = 32;
const STEP_SNAP_TOL: f64 = 1e-12;
const PARALLEL_MIN_WORK: usize = 64;

const LAPACK_ROW_MAJOR: c_int = 101;

// C-ABI status codes returned to Python wrapper
pub const STATUS_OK: c_int = 0;
pub const STATUS_INVALID_ARG: c_int = 1;
pub const STATUS_SINGULAR: c_int = 2;
pub const STATUS_DEFECTIVE: c_int = 3;
pub const STATUS_NO_CONVERGENCE: c_int = 4;
pub const STATUS_LAPACK_ERROR: c_int = 5;
pub const STATUS_CALLBACK_ERROR: c_int = 6;

// C-ABI ODE method identifiers
pub const METHOD_EXPLICIT_EULER: c_int = 0;
pub const METHOD_IMPLICIT_EULER: c_int = 1;
pub const METHOD_MIDPOINT: c_int = 2;
pub const METHOD_RK4: c_int = 3;

// ---------------------------------------------------------------------------
// Complex64 (C99 `double _Complex` / NumPy `complex128` compatible layout)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

impl Complex64 {
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.re.hypot(self.im)
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

// ---------------------------------------------------------------------------
// LAPACKE FFI bindings (system `liblapacke`)
// ---------------------------------------------------------------------------

#[link(name = "lapacke")]
extern "C" {
    fn LAPACKE_dgesdd(
        matrix_layout: c_int,
        jobz: c_char,
        m: c_int,
        n: c_int,
        a: *mut f64,
        lda: c_int,
        s: *mut f64,
        u: *mut f64,
        ldu: c_int,
        vt: *mut f64,
        ldvt: c_int,
    ) -> c_int;

    fn LAPACKE_zgesdd(
        matrix_layout: c_int,
        jobz: c_char,
        m: c_int,
        n: c_int,
        a: *mut Complex64,
        lda: c_int,
        s: *mut f64,
        u: *mut Complex64,
        ldu: c_int,
        vt: *mut Complex64,
        ldvt: c_int,
    ) -> c_int;

    fn LAPACKE_dgetrf(
        matrix_layout: c_int,
        m: c_int,
        n: c_int,
        a: *mut f64,
        lda: c_int,
        ipiv: *mut c_int,
    ) -> c_int;

    fn LAPACKE_dgetri(
        matrix_layout: c_int,
        n: c_int,
        a: *mut f64,
        lda: c_int,
        ipiv: *const c_int,
    ) -> c_int;

    fn LAPACKE_zgetrf(
        matrix_layout: c_int,
        m: c_int,
        n: c_int,
        a: *mut Complex64,
        lda: c_int,
        ipiv: *mut c_int,
    ) -> c_int;

    fn LAPACKE_zgetri(
        matrix_layout: c_int,
        n: c_int,
        a: *mut Complex64,
        lda: c_int,
        ipiv: *const c_int,
    ) -> c_int;

    fn LAPACKE_dgesv(
        matrix_layout: c_int,
        n: c_int,
        nrhs: c_int,
        a: *mut f64,
        lda: c_int,
        ipiv: *mut c_int,
        b: *mut f64,
        ldb: c_int,
    ) -> c_int;

    fn LAPACKE_dgeev(
        matrix_layout: c_int,
        jobvl: c_char,
        jobvr: c_char,
        n: c_int,
        a: *mut f64,
        lda: c_int,
        wr: *mut f64,
        wi: *mut f64,
        vl: *mut f64,
        ldvl: c_int,
        vr: *mut f64,
        ldvr: c_int,
    ) -> c_int;

    fn LAPACKE_zgeev(
        matrix_layout: c_int,
        jobvl: c_char,
        jobvr: c_char,
        n: c_int,
        a: *mut Complex64,
        lda: c_int,
        w: *mut Complex64,
        vl: *mut Complex64,
        ldvl: c_int,
        vr: *mut Complex64,
        ldvr: c_int,
    ) -> c_int;
}

// ---------------------------------------------------------------------------
// C-ABI structs and callback types
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SparsityMetrics {
    pub is_sparse: u8,
    pub sparsity_ratio: f64,
    pub density: f64,
    pub nnz: usize,
    pub total_elements: usize,
}

#[repr(C)]
#[derive(Debug)]
pub struct CsrMatrixOut {
    pub nrows: usize,
    pub ncols: usize,
    pub nnz: usize,
    pub indptr: *mut usize,
    pub indices: *mut usize,
    pub data: *mut f64,
}

/// C-ABI callback for `dy/dt = f(y, t)`. Returns `STATUS_OK` on success.
pub type RhsCallback =
    extern "C" fn(y_in: *const f64, t: f64, dy_out: *mut f64, n: usize) -> c_int;

/// C-ABI callback for `J(y, t) = df/dy` (row-major `n x n`). Returns `STATUS_OK` on success.
pub type JacCallback =
    extern "C" fn(y_in: *const f64, t: f64, jac_out: *mut f64, n: usize) -> c_int;

// ---------------------------------------------------------------------------
// Internal helpers and CSR sparse matrix representation
// ---------------------------------------------------------------------------

fn resolve_thread_count(requested: usize, work_items: usize) -> usize {
    if work_items < PARALLEL_MIN_WORK {
        return 1;
    }
    let available = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let desired = if requested == 0 { available } else { requested };
    desired.clamp(1, work_items)
}

fn to_lapack_int(val: usize) -> Result<c_int, c_int> {
    c_int::try_from(val).map_err(|_| STATUS_INVALID_ARG)
}

/// Immutable view of a Compressed Sparse Row (CSR) matrix.
#[derive(Clone, Copy)]
pub struct CsrView<'a> {
    pub nrows: usize,
    pub ncols: usize,
    pub indptr: &'a [usize],
    pub indices: &'a [usize],
    pub data: &'a [f64],
}

/// Owned Compressed Sparse Row (CSR) matrix.
#[derive(Clone, Debug)]
pub struct CsrMatrix {
    pub nrows: usize,
    pub ncols: usize,
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub data: Vec<f64>,
}

impl CsrMatrix {
    pub fn as_view(&self) -> CsrView<'_> {
        CsrView {
            nrows: self.nrows,
            ncols: self.ncols,
            indptr: &self.indptr,
            indices: &self.indices,
            data: &self.data,
        }
    }

    pub fn from_dense(dense: &[f64], nrows: usize, ncols: usize, zero_tol: f64) -> Self {
        let mut indptr = Vec::with_capacity(nrows + 1);
        let mut indices = Vec::new();
        let mut data = Vec::new();
        indptr.push(0);
        for row in 0..nrows {
            let row_offset = row * ncols;
            for col in 0..ncols {
                let val = dense[row_offset + col];
                if val.abs() > zero_tol {
                    indices.push(col);
                    data.push(val);
                }
            }
            indptr.push(indices.len());
        }
        Self {
            nrows,
            ncols,
            indptr,
            indices,
            data,
        }
    }

    /// Construct `I + alpha * L` in CSR format from a square CSR matrix `L`.
    pub fn eye_plus_scaled(l_mat: CsrView<'_>, alpha: f64) -> Result<Self, c_int> {
        if l_mat.nrows != l_mat.ncols {
            return Err(STATUS_INVALID_ARG);
        }
        let n = l_mat.nrows;
        let mut indptr = Vec::with_capacity(n + 1);
        let mut indices = Vec::with_capacity(l_mat.data.len() + n);
        let mut data = Vec::with_capacity(l_mat.data.len() + n);
        indptr.push(0);

        for row in 0..n {
            let start = l_mat.indptr[row];
            let end = l_mat.indptr[row + 1];
            let mut diag_val = 1.0;
            for idx in start..end {
                let col = l_mat.indices[idx];
                let val = alpha * l_mat.data[idx];
                if col == row {
                    diag_val += val;
                } else if val != 0.0 {
                    indices.push(col);
                    data.push(val);
                }
            }
            indices.push(row);
            data.push(diag_val);
            indptr.push(indices.len());
        }

        Ok(Self {
            nrows: n,
            ncols: n,
            indptr,
            indices,
            data,
        })
    }
}

impl<'a> CsrView<'a> {
    pub fn validate(&self) -> Result<(), c_int> {
        if self.nrows == 0 || self.ncols == 0 {
            return Err(STATUS_INVALID_ARG);
        }
        if self.indptr.len() != self.nrows + 1 {
            return Err(STATUS_INVALID_ARG);
        }
        let nnz = self.indptr[self.nrows];
        if self.indices.len() < nnz || self.data.len() < nnz {
            return Err(STATUS_INVALID_ARG);
        }
        for row in 0..self.nrows {
            let start = self.indptr[row];
            let end = self.indptr[row + 1];
            if start > end || end > nnz {
                return Err(STATUS_INVALID_ARG);
            }
            for &col in &self.indices[start..end] {
                if col >= self.ncols {
                    return Err(STATUS_INVALID_ARG);
                }
            }
        }
        Ok(())
    }

    /// Convert CSR view into column-major sparse lists `cols[col] = [(row, val), ...]`.
    fn to_csc_columns(&self) -> Vec<Vec<(usize, f64)>> {
        let mut cols = vec![Vec::new(); self.ncols];
        for row in 0..self.nrows {
            let start = self.indptr[row];
            let end = self.indptr[row + 1];
            for idx in start..end {
                let col = self.indices[idx];
                let val = self.data[idx];
                if val != 0.0 {
                    cols[col].push((row, val));
                }
            }
        }
        // Sum any duplicate (row, col) entries cleanly per column.
        for col_vec in &mut cols {
            if col_vec.len() > 1 {
                col_vec.sort_unstable_by_key(|&(r, _)| r);
                let mut write = 0usize;
                for read in 0..col_vec.len() {
                    let (r, v) = col_vec[read];
                    if write > 0 && col_vec[write - 1].0 == r {
                        col_vec[write - 1].1 += v;
                    } else {
                        col_vec[write] = (r, v);
                        write += 1;
                    }
                }
                col_vec.truncate(write);
                col_vec.retain(|&(_, v)| v != 0.0);
            }
        }
        cols
    }
}

// ---------------------------------------------------------------------------
// 1. Sparsity calculator (NUMERICAL_METHODS.md)
// ---------------------------------------------------------------------------

pub fn calculate_sparsity_dense_f64(
    data: &[f64],
    nrows: usize,
    ncols: usize,
    zero_tol: f64,
    threshold: f64,
) -> Result<SparsityMetrics, c_int> {
    if nrows == 0 || ncols == 0 || zero_tol < 0.0 || !(0.0..=1.0).contains(&threshold) {
        return Err(STATUS_INVALID_ARG);
    }
    let total_elements = nrows.checked_mul(ncols).ok_or(STATUS_INVALID_ARG)?;
    if data.len() < total_elements {
        return Err(STATUS_INVALID_ARG);
    }
    let nnz = data[..total_elements]
        .iter()
        .filter(|&&v| v.abs() > zero_tol)
        .count();
    let density = nnz as f64 / total_elements as f64;
    let sparsity_ratio = 1.0 - density;
    Ok(SparsityMetrics {
        is_sparse: u8::from(sparsity_ratio >= threshold),
        sparsity_ratio,
        density,
        nnz,
        total_elements,
    })
}

pub fn calculate_sparsity_dense_c64(
    data: &[Complex64],
    nrows: usize,
    ncols: usize,
    zero_tol: f64,
    threshold: f64,
) -> Result<SparsityMetrics, c_int> {
    if nrows == 0 || ncols == 0 || zero_tol < 0.0 || !(0.0..=1.0).contains(&threshold) {
        return Err(STATUS_INVALID_ARG);
    }
    let total_elements = nrows.checked_mul(ncols).ok_or(STATUS_INVALID_ARG)?;
    if data.len() < total_elements {
        return Err(STATUS_INVALID_ARG);
    }
    let nnz = data[..total_elements]
        .iter()
        .filter(|&&v| v.norm() > zero_tol)
        .count();
    let density = nnz as f64 / total_elements as f64;
    let sparsity_ratio = 1.0 - density;
    Ok(SparsityMetrics {
        is_sparse: u8::from(sparsity_ratio >= threshold),
        sparsity_ratio,
        density,
        nnz,
        total_elements,
    })
}

pub fn calculate_sparsity_csr_f64(
    mat: CsrView<'_>,
    zero_tol: f64,
    threshold: f64,
) -> Result<SparsityMetrics, c_int> {
    mat.validate()?;
    if zero_tol < 0.0 || !(0.0..=1.0).contains(&threshold) {
        return Err(STATUS_INVALID_ARG);
    }
    let total_elements = mat.nrows.checked_mul(mat.ncols).ok_or(STATUS_INVALID_ARG)?;
    // Sum duplicate column entries per row without densifying.
    let mut nnz = 0usize;
    let mut row_entries: Vec<(usize, f64)> = Vec::new();
    for row in 0..mat.nrows {
        let start = mat.indptr[row];
        let end = mat.indptr[row + 1];
        row_entries.clear();
        for idx in start..end {
            row_entries.push((mat.indices[idx], mat.data[idx]));
        }
        row_entries.sort_unstable_by_key(|&(c, _)| c);
        let mut i = 0usize;
        while i < row_entries.len() {
            let col = row_entries[i].0;
            let mut sum = row_entries[i].1;
            i += 1;
            while i < row_entries.len() && row_entries[i].0 == col {
                sum += row_entries[i].1;
                i += 1;
            }
            if sum.abs() > zero_tol {
                nnz += 1;
            }
        }
    }
    let density = nnz as f64 / total_elements as f64;
    let sparsity_ratio = 1.0 - density;
    Ok(SparsityMetrics {
        is_sparse: u8::from(sparsity_ratio >= threshold),
        sparsity_ratio,
        density,
        nnz,
        total_elements,
    })
}

// ---------------------------------------------------------------------------
// 2. SVD via LAPACKE (NUMERICAL_METHODS.md)
// ---------------------------------------------------------------------------

pub fn svd_values_only_f64(a: &[f64], m: usize, n: usize) -> Result<Vec<f64>, c_int> {
    if m == 0 || n == 0 || a.len() < m * n {
        return Err(STATUS_INVALID_ARG);
    }
    let mut a_copy = a[..m * n].to_vec();
    let k = m.min(n);
    let mut s = vec![0.0; k];
    let info = unsafe {
        LAPACKE_dgesdd(
            LAPACK_ROW_MAJOR,
            b'N' as c_char,
            to_lapack_int(m)?,
            to_lapack_int(n)?,
            a_copy.as_mut_ptr(),
            to_lapack_int(n)?,
            s.as_mut_ptr(),
            ptr::null_mut(),
            to_lapack_int(m)?,
            ptr::null_mut(),
            to_lapack_int(n)?,
        )
    };
    if info != 0 {
        return Err(STATUS_LAPACK_ERROR);
    }
    Ok(s)
}

pub fn svd_values_only_c64(a: &[Complex64], m: usize, n: usize) -> Result<Vec<f64>, c_int> {
    if m == 0 || n == 0 || a.len() < m * n {
        return Err(STATUS_INVALID_ARG);
    }
    let mut a_copy = a[..m * n].to_vec();
    let k = m.min(n);
    let mut s = vec![0.0; k];
    let info = unsafe {
        LAPACKE_zgesdd(
            LAPACK_ROW_MAJOR,
            b'N' as c_char,
            to_lapack_int(m)?,
            to_lapack_int(n)?,
            a_copy.as_mut_ptr(),
            to_lapack_int(n)?,
            s.as_mut_ptr(),
            ptr::null_mut(),
            to_lapack_int(m)?,
            ptr::null_mut(),
            to_lapack_int(n)?,
        )
    };
    if info != 0 {
        return Err(STATUS_LAPACK_ERROR);
    }
    Ok(s)
}

pub fn compute_svd_f64(
    a: &[f64],
    m: usize,
    n: usize,
    full_matrices: bool,
    u_out: &mut [f64],
    s_out: &mut [f64],
    vt_out: &mut [f64],
) -> Result<(), c_int> {
    if m == 0 || n == 0 || a.len() < m * n {
        return Err(STATUS_INVALID_ARG);
    }
    let k = m.min(n);
    let u_cols = if full_matrices { m } else { k };
    let vt_rows = if full_matrices { n } else { k };
    if u_out.len() < m * u_cols || s_out.len() < k || vt_out.len() < vt_rows * n {
        return Err(STATUS_INVALID_ARG);
    }

    let mut a_copy = a[..m * n].to_vec();
    let jobz = if full_matrices { b'A' } else { b'S' } as c_char;
    let info = unsafe {
        LAPACKE_dgesdd(
            LAPACK_ROW_MAJOR,
            jobz,
            to_lapack_int(m)?,
            to_lapack_int(n)?,
            a_copy.as_mut_ptr(),
            to_lapack_int(n)?,
            s_out.as_mut_ptr(),
            u_out.as_mut_ptr(),
            to_lapack_int(u_cols)?,
            vt_out.as_mut_ptr(),
            to_lapack_int(n)?,
        )
    };
    if info != 0 {
        return Err(STATUS_LAPACK_ERROR);
    }
    Ok(())
}

pub fn compute_svd_c64(
    a: &[Complex64],
    m: usize,
    n: usize,
    full_matrices: bool,
    u_out: &mut [Complex64],
    s_out: &mut [f64],
    vh_out: &mut [Complex64],
) -> Result<(), c_int> {
    if m == 0 || n == 0 || a.len() < m * n {
        return Err(STATUS_INVALID_ARG);
    }
    let k = m.min(n);
    let u_cols = if full_matrices { m } else { k };
    let vh_rows = if full_matrices { n } else { k };
    if u_out.len() < m * u_cols || s_out.len() < k || vh_out.len() < vh_rows * n {
        return Err(STATUS_INVALID_ARG);
    }

    let mut a_copy = a[..m * n].to_vec();
    let jobz = if full_matrices { b'A' } else { b'S' } as c_char;
    let info = unsafe {
        LAPACKE_zgesdd(
            LAPACK_ROW_MAJOR,
            jobz,
            to_lapack_int(m)?,
            to_lapack_int(n)?,
            a_copy.as_mut_ptr(),
            to_lapack_int(n)?,
            s_out.as_mut_ptr(),
            u_out.as_mut_ptr(),
            to_lapack_int(u_cols)?,
            vh_out.as_mut_ptr(),
            to_lapack_int(n)?,
        )
    };
    if info != 0 {
        return Err(STATUS_LAPACK_ERROR);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 3. Dense matrix inversion via LAPACKE (reuses SVD for singularity check)
// ---------------------------------------------------------------------------

fn check_singular_values(s: &[f64], singular_tol: f64) -> Result<(), c_int> {
    if singular_tol < 0.0 {
        return Err(STATUS_INVALID_ARG);
    }
    if s.is_empty() {
        return Err(STATUS_INVALID_ARG);
    }
    let s_max = s[0];
    let s_min = s[s.len() - 1];
    if !s_max.is_finite() || !s_min.is_finite() || s_max == 0.0 || s_min <= singular_tol * s_max {
        return Err(STATUS_SINGULAR);
    }
    Ok(())
}

pub fn invert_dense_f64(
    a: &[f64],
    n: usize,
    singular_tol: f64,
    inv_out: &mut [f64],
) -> Result<(), c_int> {
    if n == 0 || a.len() < n * n || inv_out.len() < n * n || singular_tol < 0.0 {
        return Err(STATUS_INVALID_ARG);
    }
    let s = svd_values_only_f64(a, n, n)?;
    check_singular_values(&s, singular_tol)?;

    inv_out[..n * n].copy_from_slice(&a[..n * n]);
    let mut ipiv = vec![0 as c_int; n];
    let n_i = to_lapack_int(n)?;

    let info_lu = unsafe {
        LAPACKE_dgetrf(
            LAPACK_ROW_MAJOR,
            n_i,
            n_i,
            inv_out.as_mut_ptr(),
            n_i,
            ipiv.as_mut_ptr(),
        )
    };
    if info_lu > 0 {
        return Err(STATUS_SINGULAR);
    }
    if info_lu < 0 {
        return Err(STATUS_LAPACK_ERROR);
    }

    let info_inv = unsafe {
        LAPACKE_dgetri(
            LAPACK_ROW_MAJOR,
            n_i,
            inv_out.as_mut_ptr(),
            n_i,
            ipiv.as_ptr(),
        )
    };
    if info_inv > 0 {
        return Err(STATUS_SINGULAR);
    }
    if info_inv < 0 {
        return Err(STATUS_LAPACK_ERROR);
    }
    if !inv_out[..n * n].iter().all(|v| v.is_finite()) {
        return Err(STATUS_SINGULAR);
    }
    Ok(())
}

pub fn invert_dense_c64(
    a: &[Complex64],
    n: usize,
    singular_tol: f64,
    inv_out: &mut [Complex64],
) -> Result<(), c_int> {
    if n == 0 || a.len() < n * n || inv_out.len() < n * n || singular_tol < 0.0 {
        return Err(STATUS_INVALID_ARG);
    }
    let s = svd_values_only_c64(a, n, n)?;
    check_singular_values(&s, singular_tol)?;

    inv_out[..n * n].copy_from_slice(&a[..n * n]);
    let mut ipiv = vec![0 as c_int; n];
    let n_i = to_lapack_int(n)?;

    let info_lu = unsafe {
        LAPACKE_zgetrf(
            LAPACK_ROW_MAJOR,
            n_i,
            n_i,
            inv_out.as_mut_ptr(),
            n_i,
            ipiv.as_mut_ptr(),
        )
    };
    if info_lu > 0 {
        return Err(STATUS_SINGULAR);
    }
    if info_lu < 0 {
        return Err(STATUS_LAPACK_ERROR);
    }

    let info_inv = unsafe {
        LAPACKE_zgetri(
            LAPACK_ROW_MAJOR,
            n_i,
            inv_out.as_mut_ptr(),
            n_i,
            ipiv.as_ptr(),
        )
    };
    if info_inv > 0 {
        return Err(STATUS_SINGULAR);
    }
    if info_inv < 0 {
        return Err(STATUS_LAPACK_ERROR);
    }
    if !inv_out[..n * n].iter().all(|v| v.is_finite()) {
        return Err(STATUS_SINGULAR);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 4. Sparse LU factorization & multicore sparse inverter / multi-RHS solver
// ---------------------------------------------------------------------------

/// Left-looking sparse LU factorization with partial pivoting: `P A = L U`.
pub struct SparseLU {
    pub n: usize,
    /// `piv_row[k]` is the original row index selected as pivot at step `k`.
    piv_row: Vec<usize>,
    /// `l_cols[k]` stores `(orig_row, l_val)` for strictly sub-diagonal entries.
    l_cols: Vec<Vec<(usize, f64)>>,
    /// `u_cols[j]` stores `(piv_step_k, u_val)` for strictly super-diagonal entries (`k < j`).
    u_cols: Vec<Vec<(usize, f64)>>,
    /// Diagonal entries `U[j, j]`.
    u_diag: Vec<f64>,
}

impl SparseLU {
    /// Factorize a square CSR matrix `A` into `P A = L U`.
    pub fn factorize(mat: CsrView<'_>, singular_tol: f64) -> Result<Self, c_int> {
        mat.validate()?;
        if mat.nrows != mat.ncols || singular_tol < 0.0 {
            return Err(STATUS_INVALID_ARG);
        }
        let n = mat.nrows;
        let a_cols = mat.to_csc_columns();

        let mut max_abs_a = 0.0_f64;
        for col in &a_cols {
            for &(_, v) in col {
                max_abs_a = max_abs_a.max(v.abs());
            }
        }
        if max_abs_a == 0.0 || !max_abs_a.is_finite() {
            return Err(STATUS_SINGULAR);
        }
        let pivot_cutoff = singular_tol * max_abs_a;

        let mut pinv = vec![usize::MAX; n];
        let mut piv_row = vec![0usize; n];
        let mut l_cols: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n);
        let mut u_cols: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n);
        let mut u_diag = vec![0.0; n];

        // Reusable sparse-column workspace (reset in O(touched) per column).
        let mut x = vec![0.0_f64; n];
        let mut touched_stamp = vec![usize::MAX; n];
        let mut heap_stamp = vec![usize::MAX; n];
        let mut touched_rows: Vec<usize> = Vec::new();
        let mut unpivoted_rows: Vec<usize> = Vec::new();
        let mut heap: BinaryHeap<Reverse<usize>> = BinaryHeap::new();

        for j in 0..n {
            touched_rows.clear();
            unpivoted_rows.clear();
            heap.clear();

            for &(r, val) in &a_cols[j] {
                x[r] += val;
                if touched_stamp[r] != j {
                    touched_stamp[r] = j;
                    touched_rows.push(r);
                    let k = pinv[r];
                    if k < j {
                        if heap_stamp[k] != j {
                            heap_stamp[k] = j;
                            heap.push(Reverse(k));
                        }
                    } else {
                        unpivoted_rows.push(r);
                    }
                }
            }

            let mut u_col = Vec::new();
            while let Some(Reverse(k)) = heap.pop() {
                let r_piv = piv_row[k];
                let u_kj = x[r_piv];
                if u_kj == 0.0 {
                    continue;
                }
                u_col.push((k, u_kj));

                for &(row_i, l_val) in &l_cols[k] {
                    x[row_i] -= l_val * u_kj;
                    if touched_stamp[row_i] != j {
                        touched_stamp[row_i] = j;
                        touched_rows.push(row_i);
                        let m = pinv[row_i];
                        if m < j {
                            if heap_stamp[m] != j {
                                heap_stamp[m] = j;
                                heap.push(Reverse(m));
                            }
                        } else {
                            unpivoted_rows.push(row_i);
                        }
                    }
                }
            }

            // Select partial pivot among unpivoted rows touched in column j.
            let mut best_row = usize::MAX;
            let mut best_abs = 0.0_f64;
            for &r in &unpivoted_rows {
                let mag = x[r].abs();
                if mag > best_abs {
                    best_abs = mag;
                    best_row = r;
                }
            }
            if best_row == usize::MAX || !best_abs.is_finite() || best_abs <= pivot_cutoff {
                return Err(STATUS_SINGULAR);
            }

            let pivot_val = x[best_row];
            pinv[best_row] = j;
            piv_row[j] = best_row;
            u_diag[j] = pivot_val;

            let mut l_col = Vec::with_capacity(unpivoted_rows.len().saturating_sub(1));
            for &r in &unpivoted_rows {
                if r != best_row {
                    let val = x[r] / pivot_val;
                    if val != 0.0 {
                        l_col.push((r, val));
                    }
                }
            }

            l_cols.push(l_col);
            u_cols.push(u_col);

            for &r in &touched_rows {
                x[r] = 0.0;
            }
        }

        Ok(Self {
            n,
            piv_row,
            l_cols,
            u_cols,
            u_diag,
        })
    }

    /// Solve `A x = b` using the precomputed `P A = L U` factors.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>, c_int> {
        if b.len() != self.n {
            return Err(STATUS_INVALID_ARG);
        }
        let mut work = b.to_vec();
        let mut sol = vec![0.0_f64; self.n];

        // Forward solve: L y = P b
        for k in 0..self.n {
            let y_k = work[self.piv_row[k]];
            sol[k] = y_k;
            if y_k != 0.0 {
                for &(row_i, l_val) in &self.l_cols[k] {
                    work[row_i] -= l_val * y_k;
                }
            }
        }

        // Backward solve: U x = y
        for j in (0..self.n).rev() {
            let x_j = sol[j] / self.u_diag[j];
            if !x_j.is_finite() {
                return Err(STATUS_SINGULAR);
            }
            sol[j] = x_j;
            if x_j != 0.0 {
                for &(row_k, u_val) in &self.u_cols[j] {
                    sol[row_k] -= u_val * x_j;
                }
            }
        }

        Ok(sol)
    }

    /// Solve `A X = B` for `nrhs` right-hand-side columns in parallel across threads.
    ///
    /// `b_cols` is stored column-major (`nrhs` contiguous slices of length `n`).
    pub fn solve_multi_rhs_parallel(
        &self,
        b_cols: &[f64],
        nrhs: usize,
        num_threads: usize,
    ) -> Result<Vec<f64>, c_int> {
        if nrhs == 0 || b_cols.len() < self.n * nrhs {
            return Err(STATUS_INVALID_ARG);
        }
        let n = self.n;
        let threads = resolve_thread_count(num_threads, nrhs);
        let mut x_cols = vec![0.0_f64; n * nrhs];

        if threads == 1 {
            for col in 0..nrhs {
                let b_slice = &b_cols[col * n..(col + 1) * n];
                let sol = self.solve(b_slice)?;
                x_cols[col * n..(col + 1) * n].copy_from_slice(&sol);
            }
            return Ok(x_cols);
        }

        let chunk_cols = nrhs.div_ceil(threads);
        let mut err_code = STATUS_OK;
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for (chunk_idx, out_chunk) in x_cols.chunks_mut(chunk_cols * n).enumerate() {
                let col_start = chunk_idx * chunk_cols;
                let cols_in_chunk = out_chunk.len() / n;
                let in_chunk = &b_cols[col_start * n..(col_start + cols_in_chunk) * n];
                handles.push(scope.spawn(move || -> Result<(), c_int> {
                    for local_c in 0..cols_in_chunk {
                        let b_slice = &in_chunk[local_c * n..(local_c + 1) * n];
                        let sol = self.solve(b_slice)?;
                        out_chunk[local_c * n..(local_c + 1) * n].copy_from_slice(&sol);
                    }
                    Ok(())
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(code)) => err_code = code,
                    Err(_) => err_code = STATUS_LAPACK_ERROR,
                }
            }
        });

        if err_code != STATUS_OK {
            return Err(err_code);
        }
        Ok(x_cols)
    }
}

/// Invert a sparse CSR square matrix using `SparseLU` and multicore column solves.
pub fn invert_sparse_csr_parallel(
    mat: CsrView<'_>,
    singular_tol: f64,
    zero_tol: f64,
    num_threads: usize,
) -> Result<CsrMatrix, c_int> {
    if zero_tol < 0.0 {
        return Err(STATUS_INVALID_ARG);
    }
    let lu = SparseLU::factorize(mat, singular_tol)?;
    let n = lu.n;
    let threads = resolve_thread_count(num_threads, n);

    // Solve A * x_j = e_j in parallel, keeping nonzeros > zero_tol per column.
    let col_chunks: Vec<Vec<Vec<(usize, f64)>>> = if threads == 1 {
        let mut all_cols = Vec::with_capacity(n);
        let mut rhs = vec![0.0_f64; n];
        for j in 0..n {
            rhs[j] = 1.0;
            let sol = lu.solve(&rhs)?;
            rhs[j] = 0.0;
            let entries: Vec<(usize, f64)> = sol
                .into_iter()
                .enumerate()
                .filter(|&(_, v)| v.abs() > zero_tol)
                .collect();
            all_cols.push(entries);
        }
        vec![all_cols]
    } else {
        let chunk_size = n.div_ceil(threads);
        let mut results: Vec<Result<Vec<Vec<(usize, f64)>>, c_int>> = Vec::with_capacity(threads);
        thread::scope(|scope| {
            let mut handles = Vec::new();
            let mut col_start = 0usize;
            while col_start < n {
                let col_end = (col_start + chunk_size).min(n);
                let lu_ref = &lu;
                handles.push(scope.spawn(move || -> Result<Vec<Vec<(usize, f64)>>, c_int> {
                    let mut local_cols = Vec::with_capacity(col_end - col_start);
                    let mut rhs = vec![0.0_f64; n];
                    for j in col_start..col_end {
                        rhs[j] = 1.0;
                        let sol = lu_ref.solve(&rhs)?;
                        rhs[j] = 0.0;
                        let entries: Vec<(usize, f64)> = sol
                            .into_iter()
                            .enumerate()
                            .filter(|&(_, v)| v.abs() > zero_tol)
                            .collect();
                        local_cols.push(entries);
                    }
                    Ok(local_cols)
                }));
                col_start = col_end;
            }
            for h in handles {
                results.push(h.join().unwrap_or(Err(STATUS_LAPACK_ERROR)));
            }
        });
        let mut unwrapped = Vec::with_capacity(results.len());
        for res in results {
            unwrapped.push(res?);
        }
        unwrapped
    };

    // Assemble columns into CSR format (columns arrive in ascending order j = 0..n).
    let mut row_counts = vec![0usize; n];
    for chunk in &col_chunks {
        for col_entries in chunk {
            for &(row, _) in col_entries {
                row_counts[row] += 1;
            }
        }
    }

    let mut indptr = Vec::with_capacity(n + 1);
    let mut total_nnz = 0usize;
    indptr.push(0);
    for &cnt in &row_counts {
        total_nnz += cnt;
        indptr.push(total_nnz);
    }

    let mut indices = vec![0usize; total_nnz];
    let mut data = vec![0.0_f64; total_nnz];
    let mut next_pos = indptr[..n].to_vec();

    let mut col_idx = 0usize;
    for chunk in col_chunks {
        for col_entries in chunk {
            for (row, val) in col_entries {
                let pos = next_pos[row];
                indices[pos] = col_idx;
                data[pos] = val;
                next_pos[row] = pos + 1;
            }
            col_idx += 1;
        }
    }

    Ok(CsrMatrix {
        nrows: n,
        ncols: n,
        indptr,
        indices,
        data,
    })
}

// ---------------------------------------------------------------------------
// 5. Matrix diagonalizer (reuses SVD + LAPACKE eig + invert_dense_c64)
// ---------------------------------------------------------------------------

pub fn diagonalize_f64(
    a: &[f64],
    n: usize,
    singular_tol: f64,
    eigvals_out: &mut [Complex64],
    eigvecs_out: &mut [Complex64],
    eigvecs_inv_out: &mut [Complex64],
) -> Result<(), c_int> {
    if n == 0
        || a.len() < n * n
        || eigvals_out.len() < n
        || eigvecs_out.len() < n * n
        || eigvecs_inv_out.len() < n * n
        || singular_tol < 0.0
    {
        return Err(STATUS_INVALID_ARG);
    }

    // Verify A is non-singular by reusing SVD.
    let s = svd_values_only_f64(a, n, n)?;
    check_singular_values(&s, singular_tol)?;

    let mut a_copy = a[..n * n].to_vec();
    let mut wr = vec![0.0_f64; n];
    let mut wi = vec![0.0_f64; n];
    let mut vr = vec![0.0_f64; n * n];
    let n_i = to_lapack_int(n)?;

    let info = unsafe {
        LAPACKE_dgeev(
            LAPACK_ROW_MAJOR,
            b'N' as c_char,
            b'V' as c_char,
            n_i,
            a_copy.as_mut_ptr(),
            n_i,
            wr.as_mut_ptr(),
            wi.as_mut_ptr(),
            ptr::null_mut(),
            n_i,
            vr.as_mut_ptr(),
            n_i,
        )
    };
    if info != 0 {
        return Err(STATUS_LAPACK_ERROR);
    }

    // Unpack real & conjugate-pair eigenpairs into Complex64 arrays.
    let mut j = 0usize;
    while j < n {
        if wi[j] == 0.0 {
            eigvals_out[j] = Complex64::new(wr[j], 0.0);
            for row in 0..n {
                eigvecs_out[row * n + j] = Complex64::new(vr[row * n + j], 0.0);
            }
            j += 1;
        } else {
            eigvals_out[j] = Complex64::new(wr[j], wi[j]);
            eigvals_out[j + 1] = Complex64::new(wr[j + 1], wi[j + 1]);
            for row in 0..n {
                let re = vr[row * n + j];
                let im = vr[row * n + j + 1];
                eigvecs_out[row * n + j] = Complex64::new(re, im);
                eigvecs_out[row * n + j + 1] = Complex64::new(re, -im);
            }
            j += 2;
        }
    }

    // Reuse complex dense inverter to compute P^{-1}; failure implies defective matrix.
    invert_dense_c64(eigvecs_out, n, singular_tol, eigvecs_inv_out)
        .map_err(|code| if code == STATUS_SINGULAR { STATUS_DEFECTIVE } else { code })
}

pub fn diagonalize_c64(
    a: &[Complex64],
    n: usize,
    singular_tol: f64,
    eigvals_out: &mut [Complex64],
    eigvecs_out: &mut [Complex64],
    eigvecs_inv_out: &mut [Complex64],
) -> Result<(), c_int> {
    if n == 0
        || a.len() < n * n
        || eigvals_out.len() < n
        || eigvecs_out.len() < n * n
        || eigvecs_inv_out.len() < n * n
        || singular_tol < 0.0
    {
        return Err(STATUS_INVALID_ARG);
    }

    let s = svd_values_only_c64(a, n, n)?;
    check_singular_values(&s, singular_tol)?;

    let mut a_copy = a[..n * n].to_vec();
    let n_i = to_lapack_int(n)?;

    let info = unsafe {
        LAPACKE_zgeev(
            LAPACK_ROW_MAJOR,
            b'N' as c_char,
            b'V' as c_char,
            n_i,
            a_copy.as_mut_ptr(),
            n_i,
            eigvals_out.as_mut_ptr(),
            ptr::null_mut(),
            n_i,
            eigvecs_out.as_mut_ptr(),
            n_i,
        )
    };
    if info != 0 {
        return Err(STATUS_LAPACK_ERROR);
    }

    invert_dense_c64(eigvecs_out, n, singular_tol, eigvecs_inv_out)
        .map_err(|code| if code == STATUS_SINGULAR { STATUS_DEFECTIVE } else { code })
}

// ---------------------------------------------------------------------------
// Dense/sparse linear solve helper (reuses calculate_sparsity + SparseLU + LAPACK)
// ---------------------------------------------------------------------------

fn solve_dense_linear_system(a: &[f64], b: &[f64], n: usize) -> Result<Vec<f64>, c_int> {
    if n == 0 || a.len() < n * n || b.len() < n {
        return Err(STATUS_INVALID_ARG);
    }
    if n == 1 {
        if a[0].abs() <= DEFAULT_SINGULAR_TOL {
            return Err(STATUS_SINGULAR);
        }
        let val = b[0] / a[0];
        if !val.is_finite() {
            return Err(STATUS_SINGULAR);
        }
        return Ok(vec![val]);
    }

    // Reuse sparsity calculator to switch to SparseLU for larger sparse Jacobians.
    if n >= SPARSE_SOLVE_MIN_DIM {
        let sp = calculate_sparsity_dense_f64(
            a,
            n,
            n,
            DEFAULT_ZERO_TOL,
            DEFAULT_SPARSITY_THRESHOLD,
        )?;
        if sp.is_sparse != 0 {
            let csr = CsrMatrix::from_dense(a, n, n, DEFAULT_ZERO_TOL);
            let lu = SparseLU::factorize(csr.as_view(), DEFAULT_SINGULAR_TOL)?;
            return lu.solve(b);
        }
    }

    let mut a_copy = a[..n * n].to_vec();
    let mut x = b[..n].to_vec();
    let mut ipiv = vec![0 as c_int; n];
    let n_i = to_lapack_int(n)?;
    let info = unsafe {
        LAPACKE_dgesv(
            LAPACK_ROW_MAJOR,
            n_i,
            1,
            a_copy.as_mut_ptr(),
            n_i,
            ipiv.as_mut_ptr(),
            x.as_mut_ptr(),
            1,
        )
    };
    if info > 0 {
        return Err(STATUS_SINGULAR);
    }
    if info < 0 {
        return Err(STATUS_LAPACK_ERROR);
    }
    if !x.iter().all(|v| v.is_finite()) {
        return Err(STATUS_SINGULAR);
    }
    Ok(x)
}

// ---------------------------------------------------------------------------
// 6-9. Single-step ODE updates for dy/dt = f(y, t)
// ---------------------------------------------------------------------------

pub fn explicit_euler_step_fn<F>(rhs: &F, y: &[f64], t: f64, dt: f64) -> Result<Vec<f64>, c_int>
where
    F: Fn(&[f64], f64, &mut [f64]) -> Result<(), c_int>,
{
    if !dt.is_finite() || y.is_empty() {
        return Err(STATUS_INVALID_ARG);
    }
    let n = y.len();
    if dt == 0.0 {
        return Ok(y.to_vec());
    }
    let mut k1 = vec![0.0_f64; n];
    rhs(y, t, &mut k1)?;
    let mut y_next = vec![0.0_f64; n];
    for i in 0..n {
        y_next[i] = y[i] + dt * k1[i];
    }
    Ok(y_next)
}

pub fn midpoint_step_fn<F>(rhs: &F, y: &[f64], t: f64, dt: f64) -> Result<Vec<f64>, c_int>
where
    F: Fn(&[f64], f64, &mut [f64]) -> Result<(), c_int>,
{
    if !dt.is_finite() || y.is_empty() {
        return Err(STATUS_INVALID_ARG);
    }
    let n = y.len();
    if dt == 0.0 {
        return Ok(y.to_vec());
    }
    let half_dt = 0.5 * dt;
    // Reuse explicit_euler_step_fn for the midpoint half-step state.
    let y_mid = explicit_euler_step_fn(rhs, y, t, half_dt)?;
    let mut k2 = vec![0.0_f64; n];
    rhs(&y_mid, t + half_dt, &mut k2)?;
    let mut y_next = vec![0.0_f64; n];
    for i in 0..n {
        y_next[i] = y[i] + dt * k2[i];
    }
    Ok(y_next)
}

pub fn rk4_step_fn<F>(rhs: &F, y: &[f64], t: f64, dt: f64) -> Result<Vec<f64>, c_int>
where
    F: Fn(&[f64], f64, &mut [f64]) -> Result<(), c_int>,
{
    if !dt.is_finite() || y.is_empty() {
        return Err(STATUS_INVALID_ARG);
    }
    let n = y.len();
    if dt == 0.0 {
        return Ok(y.to_vec());
    }
    let half_dt = 0.5 * dt;
    let mut k1 = vec![0.0_f64; n];
    let mut k2 = vec![0.0_f64; n];
    let mut k3 = vec![0.0_f64; n];
    let mut k4 = vec![0.0_f64; n];
    let mut scratch = vec![0.0_f64; n];

    rhs(y, t, &mut k1)?;

    for i in 0..n {
        scratch[i] = y[i] + half_dt * k1[i];
    }
    rhs(&scratch, t + half_dt, &mut k2)?;

    for i in 0..n {
        scratch[i] = y[i] + half_dt * k2[i];
    }
    rhs(&scratch, t + half_dt, &mut k3)?;

    for i in 0..n {
        scratch[i] = y[i] + dt * k3[i];
    }
    rhs(&scratch, t + dt, &mut k4)?;

    let factor = dt / 6.0;
    let mut y_next = vec![0.0_f64; n];
    for i in 0..n {
        y_next[i] = y[i] + factor * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
    Ok(y_next)
}

/// Forward finite-difference Jacobian `df/dy` (row-major `n x n`), sequential or multicore.
pub fn estimate_jacobian_parallel_fn<F>(
    rhs: &F,
    y: &[f64],
    t: f64,
    f_at_y: Option<&[f64]>,
    fd_eps: f64,
    num_threads: usize,
) -> Result<Vec<f64>, c_int>
where
    F: Fn(&[f64], f64, &mut [f64]) -> Result<(), c_int> + Sync,
{
    if y.is_empty() || !fd_eps.is_finite() || fd_eps <= 0.0 {
        return Err(STATUS_INVALID_ARG);
    }
    let n = y.len();
    let f0_owned: Vec<f64>;
    let f0 = match f_at_y {
        Some(slice) if slice.len() == n => slice,
        Some(_) => return Err(STATUS_INVALID_ARG),
        None => {
            let mut buf = vec![0.0_f64; n];
            rhs(y, t, &mut buf)?;
            f0_owned = buf;
            &f0_owned
        }
    };

    let threads = if num_threads == 1 || n < 2 {
        1
    } else {
        let available = thread::available_parallelism()
            .map(|c| c.get())
            .unwrap_or(1);
        let desired = if num_threads == 0 { available } else { num_threads };
        desired.clamp(1, n)
    };

    if threads == 1 {
        let mut jac = vec![0.0_f64; n * n];
        let mut perturbed = y.to_vec();
        let mut f_pert = vec![0.0_f64; n];
        for col in 0..n {
            let step = fd_eps * y[col].abs().max(1.0);
            let orig = perturbed[col];
            perturbed[col] = orig + step;
            rhs(&perturbed, t, &mut f_pert)?;
            perturbed[col] = orig;
            let inv_step = 1.0 / step;
            for row in 0..n {
                jac[row * n + col] = (f_pert[row] - f0[row]) * inv_step;
            }
        }
        return Ok(jac);
    }

    // Parallel column evaluation, then scatter into row-major output.
    let chunk_cols = n.div_ceil(threads);
    let mut chunk_results: Vec<Result<Vec<(usize, Vec<f64>)>, c_int>> = Vec::with_capacity(threads);
    thread::scope(|scope| {
        let mut handles = Vec::new();
        let mut col_start = 0usize;
        while col_start < n {
            let col_end = (col_start + chunk_cols).min(n);
            handles.push(scope.spawn(move || -> Result<Vec<(usize, Vec<f64>)>, c_int> {
                let mut local = Vec::with_capacity(col_end - col_start);
                let mut perturbed = y.to_vec();
                let mut f_pert = vec![0.0_f64; n];
                for col in col_start..col_end {
                    let step = fd_eps * y[col].abs().max(1.0);
                    let orig = perturbed[col];
                    perturbed[col] = orig + step;
                    rhs(&perturbed, t, &mut f_pert)?;
                    perturbed[col] = orig;
                    let inv_step = 1.0 / step;
                    let mut col_vals = vec![0.0_f64; n];
                    for row in 0..n {
                        col_vals[row] = (f_pert[row] - f0[row]) * inv_step;
                    }
                    local.push((col, col_vals));
                }
                Ok(local)
            }));
            col_start = col_end;
        }
        for h in handles {
            chunk_results.push(h.join().unwrap_or(Err(STATUS_CALLBACK_ERROR)));
        }
    });

    let mut jac = vec![0.0_f64; n * n];
    for res in chunk_results {
        for (col, col_vals) in res? {
            for row in 0..n {
                jac[row * n + col] = col_vals[row];
            }
        }
    }
    Ok(jac)
}

pub fn implicit_euler_step_fn<F, J>(
    rhs: &F,
    jac_opt: Option<&J>,
    y: &[f64],
    t: f64,
    dt: f64,
    tol: f64,
    max_iter: usize,
    fd_eps: f64,
) -> Result<Vec<f64>, c_int>
where
    F: Fn(&[f64], f64, &mut [f64]) -> Result<(), c_int> + Sync,
    J: Fn(&[f64], f64, &mut [f64]) -> Result<(), c_int>,
{
    if !dt.is_finite() || y.is_empty() || tol <= 0.0 || max_iter == 0 || fd_eps <= 0.0 {
        return Err(STATUS_INVALID_ARG);
    }
    let n = y.len();
    if dt == 0.0 {
        return Ok(y.to_vec());
    }

    let t_next = t + dt;
    let mut z = y.to_vec();
    let mut f_z = vec![0.0_f64; n];
    let mut neg_residual = vec![0.0_f64; n];
    let mut jac_buf = vec![0.0_f64; n * n];

    for _ in 0..max_iter {
        rhs(&z, t_next, &mut f_z)?;

        let mut res_norm = 0.0_f64;
        let mut z_norm = 0.0_f64;
        for i in 0..n {
            let r = z[i] - y[i] - dt * f_z[i];
            neg_residual[i] = -r;
            res_norm = res_norm.max(r.abs());
            z_norm = z_norm.max(z[i].abs());
        }
        if res_norm <= tol * (1.0 + z_norm) {
            return Ok(z);
        }

        if let Some(jac_fn) = jac_opt {
            jac_fn(&z, t_next, &mut jac_buf)?;
        } else {
            let est = estimate_jacobian_parallel_fn(rhs, &z, t_next, Some(&f_z), fd_eps, 1)?;
            jac_buf.copy_from_slice(&est);
        }

        // Form Newton matrix M = I - dt * J_f in place.
        for row in 0..n {
            let row_offset = row * n;
            for col in 0..n {
                let diag = if row == col { 1.0 } else { 0.0 };
                jac_buf[row_offset + col] = diag - dt * jac_buf[row_offset + col];
            }
        }

        let delta = solve_dense_linear_system(&jac_buf, &neg_residual, n)?;
        for i in 0..n {
            z[i] += delta[i];
        }
    }

    // Final residual check after last Newton update.
    rhs(&z, t_next, &mut f_z)?;
    let mut res_norm = 0.0_f64;
    let mut z_norm = 0.0_f64;
    for i in 0..n {
        let r = z[i] - y[i] - dt * f_z[i];
        res_norm = res_norm.max(r.abs());
        z_norm = z_norm.max(z[i].abs());
    }
    if res_norm <= tol * (1.0 + z_norm) {
        return Ok(z);
    }
    Err(STATUS_NO_CONVERGENCE)
}

// ---------------------------------------------------------------------------
// 10. Simple ODE solver (reuses all 4 single-step updaters)
// ---------------------------------------------------------------------------

pub fn compute_time_grid(t_start: f64, t_end: f64, dt: f64) -> Result<Vec<f64>, c_int> {
    if !t_start.is_finite() || !t_end.is_finite() || !dt.is_finite() || dt <= 0.0 {
        return Err(STATUS_INVALID_ARG);
    }
    let mut times = vec![t_start];
    if t_end == t_start {
        return Ok(times);
    }
    let direction = if t_end > t_start { 1.0 } else { -1.0 };
    let mut t_curr = t_start;
    while (t_end - t_curr).abs() > STEP_SNAP_TOL * dt {
        let remaining = (t_end - t_curr).abs();
        let is_final = remaining <= dt * (1.0 + STEP_SNAP_TOL);
        let step_dt = direction * if is_final { remaining } else { dt };
        t_curr = if is_final { t_end } else { t_curr + step_dt };
        times.push(t_curr);
    }
    Ok(times)
}

pub fn solve_ode_fn<F, J>(
    rhs: &F,
    jac_opt: Option<&J>,
    y0: &[f64],
    t_start: f64,
    t_end: f64,
    dt: f64,
    method: c_int,
    implicit_tol: f64,
    implicit_max_iter: usize,
    fd_eps: f64,
) -> Result<(Vec<f64>, Vec<f64>), c_int>
where
    F: Fn(&[f64], f64, &mut [f64]) -> Result<(), c_int> + Sync,
    J: Fn(&[f64], f64, &mut [f64]) -> Result<(), c_int>,
{
    if y0.is_empty() {
        return Err(STATUS_INVALID_ARG);
    }
    if !(METHOD_EXPLICIT_EULER..=METHOD_RK4).contains(&method) {
        return Err(STATUS_INVALID_ARG);
    }

    let times = compute_time_grid(t_start, t_end, dt)?;
    let n = y0.len();
    let n_points = times.len();
    let mut y_history = vec![0.0_f64; n_points * n];
    y_history[..n].copy_from_slice(y0);

    let mut y_curr = y0.to_vec();
    for step in 0..n_points - 1 {
        let t_curr = times[step];
        let step_dt = times[step + 1] - t_curr;
        y_curr = match method {
            METHOD_EXPLICIT_EULER => explicit_euler_step_fn(rhs, &y_curr, t_curr, step_dt)?,
            METHOD_IMPLICIT_EULER => implicit_euler_step_fn(
                rhs,
                jac_opt,
                &y_curr,
                t_curr,
                step_dt,
                implicit_tol,
                implicit_max_iter,
                fd_eps,
            )?,
            METHOD_MIDPOINT => midpoint_step_fn(rhs, &y_curr, t_curr, step_dt)?,
            METHOD_RK4 => rk4_step_fn(rhs, &y_curr, t_curr, step_dt)?,
            _ => return Err(STATUS_INVALID_ARG),
        };
        let dst = (step + 1) * n;
        y_history[dst..dst + n].copy_from_slice(&y_curr);
    }

    Ok((times, y_history))
}

// ---------------------------------------------------------------------------
// HPC / Multicore sparse routines (std::thread::scope)
// ---------------------------------------------------------------------------

/// Multicore CSR matrix-vector product `y = A * x`.
pub fn csr_matvec_parallel(
    mat: CsrView<'_>,
    x: &[f64],
    y_out: &mut [f64],
    num_threads: usize,
) -> Result<(), c_int> {
    mat.validate()?;
    if x.len() < mat.ncols || y_out.len() < mat.nrows {
        return Err(STATUS_INVALID_ARG);
    }
    let nrows = mat.nrows;
    let threads = resolve_thread_count(num_threads, nrows);

    if threads == 1 {
        for row in 0..nrows {
            let start = mat.indptr[row];
            let end = mat.indptr[row + 1];
            let mut sum = 0.0_f64;
            for idx in start..end {
                sum += mat.data[idx] * x[mat.indices[idx]];
            }
            y_out[row] = sum;
        }
        return Ok(());
    }

    let chunk_rows = nrows.div_ceil(threads);
    thread::scope(|scope| {
        for (chunk_idx, y_chunk) in y_out[..nrows].chunks_mut(chunk_rows).enumerate() {
            let row_start = chunk_idx * chunk_rows;
            scope.spawn(move || {
                for (offset, dst) in y_chunk.iter_mut().enumerate() {
                    let row = row_start + offset;
                    let start = mat.indptr[row];
                    let end = mat.indptr[row + 1];
                    let mut sum = 0.0_f64;
                    for idx in start..end {
                        sum += mat.data[idx] * x[mat.indices[idx]];
                    }
                    *dst = sum;
                }
            });
        }
    });
    Ok(())
}

fn dot_product(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn l2_norm(a: &[f64]) -> f64 {
    dot_product(a, a).sqrt()
}

fn extract_jacobi_inv_diag(mat: CsrView<'_>) -> Vec<f64> {
    let n = mat.nrows;
    let mut inv_diag = vec![1.0_f64; n];
    for row in 0..n {
        let start = mat.indptr[row];
        let end = mat.indptr[row + 1];
        let mut d = 0.0_f64;
        for idx in start..end {
            if mat.indices[idx] == row {
                d += mat.data[idx];
            }
        }
        if d.abs() > DEFAULT_SINGULAR_TOL {
            inv_diag[row] = 1.0 / d;
        }
    }
    inv_diag
}

/// Multicore Jacobi-preconditioned Conjugate Gradient solver for SPD sparse `A x = b`.
///
/// Reuses `csr_matvec_parallel` internally.
pub fn csr_solve_cg_parallel(
    mat: CsrView<'_>,
    b: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iter: usize,
    num_threads: usize,
) -> Result<usize, c_int> {
    mat.validate()?;
    if mat.nrows != mat.ncols || b.len() < mat.nrows || x.len() < mat.nrows {
        return Err(STATUS_INVALID_ARG);
    }
    if tol <= 0.0 || max_iter == 0 {
        return Err(STATUS_INVALID_ARG);
    }
    let n = mat.nrows;
    let b_norm = l2_norm(&b[..n]);
    if b_norm == 0.0 {
        x[..n].fill(0.0);
        return Ok(0);
    }
    let stop_tol = tol * b_norm;
    let inv_diag = extract_jacobi_inv_diag(mat);

    let mut ap = vec![0.0_f64; n];
    csr_matvec_parallel(mat, &x[..n], &mut ap, num_threads)?;

    let mut r = vec![0.0_f64; n];
    let mut z = vec![0.0_f64; n];
    for i in 0..n {
        r[i] = b[i] - ap[i];
        z[i] = inv_diag[i] * r[i];
    }
    if l2_norm(&r) <= stop_tol {
        return Ok(0);
    }

    let mut p = z.clone();
    let mut rz_old = dot_product(&r, &z);

    for iter in 1..=max_iter {
        csr_matvec_parallel(mat, &p, &mut ap, num_threads)?;
        let p_ap = dot_product(&p, &ap);
        if !p_ap.is_finite() || p_ap.abs() <= 1e-30 {
            return Err(STATUS_SINGULAR);
        }
        let alpha = rz_old / p_ap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        if l2_norm(&r) <= stop_tol {
            return Ok(iter);
        }
        for i in 0..n {
            z[i] = inv_diag[i] * r[i];
        }
        let rz_new = dot_product(&r, &z);
        if rz_old.abs() <= 1e-30 {
            return Err(STATUS_NO_CONVERGENCE);
        }
        let beta = rz_new / rz_old;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz_old = rz_new;
    }

    Err(STATUS_NO_CONVERGENCE)
}

/// Multicore Jacobi-preconditioned BiCGSTAB solver for general sparse `A x = b`.
///
/// Reuses `csr_matvec_parallel` internally.
pub fn csr_solve_bicgstab_parallel(
    mat: CsrView<'_>,
    b: &[f64],
    x: &mut [f64],
    tol: f64,
    max_iter: usize,
    num_threads: usize,
) -> Result<usize, c_int> {
    mat.validate()?;
    if mat.nrows != mat.ncols || b.len() < mat.nrows || x.len() < mat.nrows {
        return Err(STATUS_INVALID_ARG);
    }
    if tol <= 0.0 || max_iter == 0 {
        return Err(STATUS_INVALID_ARG);
    }
    let n = mat.nrows;
    let b_norm = l2_norm(&b[..n]);
    if b_norm == 0.0 {
        x[..n].fill(0.0);
        return Ok(0);
    }
    let stop_tol = tol * b_norm;
    let inv_diag = extract_jacobi_inv_diag(mat);

    let mut v = vec![0.0_f64; n];
    csr_matvec_parallel(mat, &x[..n], &mut v, num_threads)?;

    let mut r = vec![0.0_f64; n];
    for i in 0..n {
        r[i] = b[i] - v[i];
    }
    if l2_norm(&r) <= stop_tol {
        return Ok(0);
    }

    let r_hat = r.clone();
    let mut p = vec![0.0_f64; n];
    let mut y_vec = vec![0.0_f64; n];
    let mut z_vec = vec![0.0_f64; n];
    let mut s = vec![0.0_f64; n];
    let mut t_vec = vec![0.0_f64; n];
    v.fill(0.0);

    let mut rho_prev = 1.0_f64;
    let mut alpha = 1.0_f64;
    let mut omega = 1.0_f64;

    for iter in 1..=max_iter {
        let rho = dot_product(&r_hat, &r);
        if !rho.is_finite() || rho.abs() <= 1e-30 {
            return Err(STATUS_NO_CONVERGENCE);
        }
        if iter == 1 {
            p.copy_from_slice(&r);
        } else {
            let beta = (rho / rho_prev) * (alpha / omega);
            for i in 0..n {
                p[i] = r[i] + beta * (p[i] - omega * v[i]);
            }
        }

        for i in 0..n {
            y_vec[i] = inv_diag[i] * p[i];
        }
        csr_matvec_parallel(mat, &y_vec, &mut v, num_threads)?;

        let r_hat_v = dot_product(&r_hat, &v);
        if !r_hat_v.is_finite() || r_hat_v.abs() <= 1e-30 {
            return Err(STATUS_NO_CONVERGENCE);
        }
        alpha = rho / r_hat_v;

        for i in 0..n {
            s[i] = r[i] - alpha * v[i];
        }
        if l2_norm(&s) <= stop_tol {
            for i in 0..n {
                x[i] += alpha * y_vec[i];
            }
            return Ok(iter);
        }

        for i in 0..n {
            z_vec[i] = inv_diag[i] * s[i];
        }
        csr_matvec_parallel(mat, &z_vec, &mut t_vec, num_threads)?;

        let tt = dot_product(&t_vec, &t_vec);
        if !tt.is_finite() || tt <= 1e-30 {
            return Err(STATUS_NO_CONVERGENCE);
        }
        omega = dot_product(&t_vec, &s) / tt;
        if !omega.is_finite() || omega.abs() <= 1e-30 {
            return Err(STATUS_NO_CONVERGENCE);
        }

        for i in 0..n {
            x[i] += alpha * y_vec[i] + omega * z_vec[i];
            r[i] = s[i] - omega * t_vec[i];
        }
        if l2_norm(&r) <= stop_tol {
            return Ok(iter);
        }
        rho_prev = rho;
    }

    Err(STATUS_NO_CONVERGENCE)
}

// ---------------------------------------------------------------------------
// 11. Semi-discrete ODE-PDE solver: dy/dt + L(y, t) = f(y, t)
// ---------------------------------------------------------------------------

/// Solve linear homogeneous ODE-PDE `dy/dt + L y = 0` for a batch of initial states
/// in parallel across CPU cores, reusing a shared `SparseLU` factorization for
/// `method == METHOD_IMPLICIT_EULER`.
pub fn solve_ode_pde_csr_batch_parallel(
    l_mat: CsrView<'_>,
    y0_batch: &[f64],
    batch_size: usize,
    t_start: f64,
    t_end: f64,
    dt: f64,
    method: c_int,
    num_threads: usize,
) -> Result<(Vec<f64>, Vec<f64>), c_int> {
    l_mat.validate()?;
    if l_mat.nrows != l_mat.ncols || batch_size == 0 || y0_batch.len() < batch_size * l_mat.nrows {
        return Err(STATUS_INVALID_ARG);
    }
    if !(METHOD_EXPLICIT_EULER..=METHOD_RK4).contains(&method) {
        return Err(STATUS_INVALID_ARG);
    }

    let n = l_mat.nrows;
    let times = compute_time_grid(t_start, t_end, dt)?;
    let n_points = times.len();
    let traj_len = n_points * n;
    let mut all_histories = vec![0.0_f64; batch_size * traj_len];

    // Pre-factorize (I + step_dt * L) once for implicit Euler (and final clamped step if distinct).
    let (lu_main, lu_final): (Option<SparseLU>, Option<SparseLU>) =
        if method == METHOD_IMPLICIT_EULER && n_points > 1 {
            let main_dt = times[1] - times[0];
            let m_main = CsrMatrix::eye_plus_scaled(l_mat, main_dt)?;
            let fac_main = SparseLU::factorize(m_main.as_view(), DEFAULT_SINGULAR_TOL)?;

            let last_dt = times[n_points - 1] - times[n_points - 2];
            let fac_final = if (last_dt - main_dt).abs() > STEP_SNAP_TOL * dt {
                let m_final = CsrMatrix::eye_plus_scaled(l_mat, last_dt)?;
                Some(SparseLU::factorize(m_final.as_view(), DEFAULT_SINGULAR_TOL)?)
            } else {
                None
            };
            (Some(fac_main), fac_final)
        } else {
            (None, None)
        };

    // Parallelism strategy: parallelize over batch trajectories when batch_size > 1,
    // or parallelize inside csr_matvec_parallel when batch_size == 1.
    let inner_matvec_threads = if batch_size == 1 { num_threads } else { 1 };
    let batch_threads = if batch_size == 1 {
        1
    } else {
        let available = thread::available_parallelism()
            .map(|c| c.get())
            .unwrap_or(1);
        let desired = if num_threads == 0 { available } else { num_threads };
        desired.clamp(1, batch_size)
    };

    let solve_one = |y0: &[f64], out_traj: &mut [f64]| -> Result<(), c_int> {
        out_traj[..n].copy_from_slice(y0);
        if n_points == 1 {
            return Ok(());
        }
        let mut y_curr = y0.to_vec();

        if method == METHOD_IMPLICIT_EULER {
            let main_fac = lu_main.as_ref().ok_or(STATUS_INVALID_ARG)?;
            let last_step_idx = n_points - 2;
            for step in 0..n_points - 1 {
                let fac = if step == last_step_idx {
                    lu_final.as_ref().unwrap_or(main_fac)
                } else {
                    main_fac
                };
                y_curr = fac.solve(&y_curr)?;
                let dst = (step + 1) * n;
                out_traj[dst..dst + n].copy_from_slice(&y_curr);
            }
            return Ok(());
        }

        let rhs = |state: &[f64], _t: f64, dy: &mut [f64]| -> Result<(), c_int> {
            csr_matvec_parallel(l_mat, state, dy, inner_matvec_threads)?;
            for v in dy.iter_mut() {
                *v = -*v;
            }
            Ok(())
        };

        for step in 0..n_points - 1 {
            let t_curr = times[step];
            let step_dt = times[step + 1] - t_curr;
            y_curr = match method {
                METHOD_EXPLICIT_EULER => explicit_euler_step_fn(&rhs, &y_curr, t_curr, step_dt)?,
                METHOD_MIDPOINT => midpoint_step_fn(&rhs, &y_curr, t_curr, step_dt)?,
                METHOD_RK4 => rk4_step_fn(&rhs, &y_curr, t_curr, step_dt)?,
                _ => return Err(STATUS_INVALID_ARG),
            };
            let dst = (step + 1) * n;
            out_traj[dst..dst + n].copy_from_slice(&y_curr);
        }
        Ok(())
    };

    if batch_threads == 1 {
        for b in 0..batch_size {
            let y0 = &y0_batch[b * n..(b + 1) * n];
            let out_traj = &mut all_histories[b * traj_len..(b + 1) * traj_len];
            solve_one(y0, out_traj)?;
        }
    } else {
        let chunk_b = batch_size.div_ceil(batch_threads);
        let mut err_code = STATUS_OK;
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for (chunk_idx, out_chunk) in all_histories.chunks_mut(chunk_b * traj_len).enumerate() {
                let b_start = chunk_idx * chunk_b;
                let count = out_chunk.len() / traj_len;
                let y0_chunk = &y0_batch[b_start * n..(b_start + count) * n];
                handles.push(scope.spawn(move || -> Result<(), c_int> {
                    for local_b in 0..count {
                        let y0 = &y0_chunk[local_b * n..(local_b + 1) * n];
                        let out_traj = &mut out_chunk[local_b * traj_len..(local_b + 1) * traj_len];
                        solve_one(y0, out_traj)?;
                    }
                    Ok(())
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(code)) => err_code = code,
                    Err(_) => err_code = STATUS_LAPACK_ERROR,
                }
            }
        });
        if err_code != STATUS_OK {
            return Err(err_code);
        }
    }

    Ok((times, all_histories))
}

/// Solve `dy/dt + L y = f(y, t)` with CSR matrix `L` and optional RHS/Jacobian closures.
#[allow(clippy::too_many_arguments)]
pub fn solve_ode_pde_csr_fn<F, J>(
    l_mat: CsrView<'_>,
    rhs_opt: Option<&F>,
    jac_opt: Option<&J>,
    y0: &[f64],
    t_start: f64,
    t_end: f64,
    dt: f64,
    method: c_int,
    implicit_tol: f64,
    implicit_max_iter: usize,
    fd_eps: f64,
    num_threads: usize,
) -> Result<(Vec<f64>, Vec<f64>), c_int>
where
    F: Fn(&[f64], f64, &mut [f64]) -> Result<(), c_int> + Sync,
    J: Fn(&[f64], f64, &mut [f64]) -> Result<(), c_int>,
{
    l_mat.validate()?;
    let n = l_mat.nrows;
    if l_mat.ncols != n || y0.len() != n {
        return Err(STATUS_INVALID_ARG);
    }

    // Fast pure-Rust path for homogeneous PDE dy/dt + L y = 0.
    if rhs_opt.is_none() {
        return solve_ode_pde_csr_batch_parallel(
            l_mat,
            y0,
            1,
            t_start,
            t_end,
            dt,
            method,
            num_threads,
        );
    }

    let rhs_fn = rhs_opt.unwrap();
    let combined_rhs = |state: &[f64], t: f64, dy: &mut [f64]| -> Result<(), c_int> {
        let mut l_y = vec![0.0_f64; n];
        csr_matvec_parallel(l_mat, state, &mut l_y, num_threads)?;
        rhs_fn(state, t, dy)?;
        for i in 0..n {
            dy[i] -= l_y[i];
        }
        Ok(())
    };

    if let Some(jac_fn) = jac_opt {
        let combined_jac = |state: &[f64], t: f64, jac_out: &mut [f64]| -> Result<(), c_int> {
            jac_fn(state, t, jac_out)?;
            for row in 0..n {
                let row_offset = row * n;
                let start = l_mat.indptr[row];
                let end = l_mat.indptr[row + 1];
                for idx in start..end {
                    let col = l_mat.indices[idx];
                    jac_out[row_offset + col] -= l_mat.data[idx];
                }
            }
            Ok(())
        };
        solve_ode_fn(
            &combined_rhs,
            Some(&combined_jac),
            y0,
            t_start,
            t_end,
            dt,
            method,
            implicit_tol,
            implicit_max_iter,
            fd_eps,
        )
    } else {
        let no_jac: Option<&fn(&[f64], f64, &mut [f64]) -> Result<(), c_int>> = None;
        solve_ode_fn(
            &combined_rhs,
            no_jac,
            y0,
            t_start,
            t_end,
            dt,
            method,
            implicit_tol,
            implicit_max_iter,
            fd_eps,
        )
    }
}

// ---------------------------------------------------------------------------
// C-ABI exports wrapped by `iem/numerical_methods.py`
// ---------------------------------------------------------------------------

fn csr_matrix_into_out(csr: CsrMatrix, out: &mut CsrMatrixOut) {
    let nnz = csr.data.len();
    let indptr_ptr = Box::into_raw(csr.indptr.into_boxed_slice()) as *mut usize;
    let indices_ptr = Box::into_raw(csr.indices.into_boxed_slice()) as *mut usize;
    let data_ptr = Box::into_raw(csr.data.into_boxed_slice()) as *mut f64;
    out.nrows = csr.nrows;
    out.ncols = csr.ncols;
    out.nnz = nnz;
    out.indptr = indptr_ptr;
    out.indices = indices_ptr;
    out.data = data_ptr;
}

/// Free heap buffers owned by a `CsrMatrixOut` produced by Rust.
#[no_mangle]
pub unsafe extern "C" fn iem_free_csr_f64(csr: *mut CsrMatrixOut) {
    if csr.is_null() {
        return;
    }
    let mat = &mut *csr;
    if !mat.indptr.is_null() {
        let _ = Box::from_raw(ptr::slice_from_raw_parts_mut(mat.indptr, mat.nrows + 1));
        mat.indptr = ptr::null_mut();
    }
    if !mat.indices.is_null() {
        let _ = Box::from_raw(ptr::slice_from_raw_parts_mut(mat.indices, mat.nnz));
        mat.indices = ptr::null_mut();
    }
    if !mat.data.is_null() {
        let _ = Box::from_raw(ptr::slice_from_raw_parts_mut(mat.data, mat.nnz));
        mat.data = ptr::null_mut();
    }
    mat.nrows = 0;
    mat.ncols = 0;
    mat.nnz = 0;
}

#[no_mangle]
pub unsafe extern "C" fn iem_sparsity_dense_f64(
    data: *const f64,
    nrows: usize,
    ncols: usize,
    zero_tol: f64,
    threshold: f64,
    out: *mut SparsityMetrics,
) -> c_int {
    if data.is_null() || out.is_null() {
        return STATUS_INVALID_ARG;
    }
    let total = match nrows.checked_mul(ncols) {
        Some(v) if v > 0 => v,
        _ => return STATUS_INVALID_ARG,
    };
    let slice = slice::from_raw_parts(data, total);
    match calculate_sparsity_dense_f64(slice, nrows, ncols, zero_tol, threshold) {
        Ok(metrics) => {
            *out = metrics;
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_sparsity_dense_c64(
    data: *const Complex64,
    nrows: usize,
    ncols: usize,
    zero_tol: f64,
    threshold: f64,
    out: *mut SparsityMetrics,
) -> c_int {
    if data.is_null() || out.is_null() {
        return STATUS_INVALID_ARG;
    }
    let total = match nrows.checked_mul(ncols) {
        Some(v) if v > 0 => v,
        _ => return STATUS_INVALID_ARG,
    };
    let slice = slice::from_raw_parts(data, total);
    match calculate_sparsity_dense_c64(slice, nrows, ncols, zero_tol, threshold) {
        Ok(metrics) => {
            *out = metrics;
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_sparsity_csr_f64(
    nrows: usize,
    ncols: usize,
    indptr: *const usize,
    indices: *const usize,
    data: *const f64,
    nnz: usize,
    zero_tol: f64,
    threshold: f64,
    out: *mut SparsityMetrics,
) -> c_int {
    if indptr.is_null() || out.is_null() || (nnz > 0 && (indices.is_null() || data.is_null())) {
        return STATUS_INVALID_ARG;
    }
    let view = CsrView {
        nrows,
        ncols,
        indptr: slice::from_raw_parts(indptr, nrows + 1),
        indices: if nnz == 0 {
            &[]
        } else {
            slice::from_raw_parts(indices, nnz)
        },
        data: if nnz == 0 {
            &[]
        } else {
            slice::from_raw_parts(data, nnz)
        },
    };
    match calculate_sparsity_csr_f64(view, zero_tol, threshold) {
        Ok(metrics) => {
            *out = metrics;
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_svd_f64(
    a: *const f64,
    m: usize,
    n: usize,
    full_matrices: u8,
    u_out: *mut f64,
    s_out: *mut f64,
    vt_out: *mut f64,
) -> c_int {
    if a.is_null() || u_out.is_null() || s_out.is_null() || vt_out.is_null() || m == 0 || n == 0 {
        return STATUS_INVALID_ARG;
    }
    let full = full_matrices != 0;
    let k = m.min(n);
    let u_cols = if full { m } else { k };
    let vt_rows = if full { n } else { k };
    match compute_svd_f64(
        slice::from_raw_parts(a, m * n),
        m,
        n,
        full,
        slice::from_raw_parts_mut(u_out, m * u_cols),
        slice::from_raw_parts_mut(s_out, k),
        slice::from_raw_parts_mut(vt_out, vt_rows * n),
    ) {
        Ok(()) => STATUS_OK,
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_svd_c64(
    a: *const Complex64,
    m: usize,
    n: usize,
    full_matrices: u8,
    u_out: *mut Complex64,
    s_out: *mut f64,
    vh_out: *mut Complex64,
) -> c_int {
    if a.is_null() || u_out.is_null() || s_out.is_null() || vh_out.is_null() || m == 0 || n == 0 {
        return STATUS_INVALID_ARG;
    }
    let full = full_matrices != 0;
    let k = m.min(n);
    let u_cols = if full { m } else { k };
    let vh_rows = if full { n } else { k };
    match compute_svd_c64(
        slice::from_raw_parts(a, m * n),
        m,
        n,
        full,
        slice::from_raw_parts_mut(u_out, m * u_cols),
        slice::from_raw_parts_mut(s_out, k),
        slice::from_raw_parts_mut(vh_out, vh_rows * n),
    ) {
        Ok(()) => STATUS_OK,
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_invert_dense_f64(
    a: *const f64,
    n: usize,
    singular_tol: f64,
    inv_out: *mut f64,
) -> c_int {
    if a.is_null() || inv_out.is_null() || n == 0 {
        return STATUS_INVALID_ARG;
    }
    match invert_dense_f64(
        slice::from_raw_parts(a, n * n),
        n,
        singular_tol,
        slice::from_raw_parts_mut(inv_out, n * n),
    ) {
        Ok(()) => STATUS_OK,
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_invert_dense_c64(
    a: *const Complex64,
    n: usize,
    singular_tol: f64,
    inv_out: *mut Complex64,
) -> c_int {
    if a.is_null() || inv_out.is_null() || n == 0 {
        return STATUS_INVALID_ARG;
    }
    match invert_dense_c64(
        slice::from_raw_parts(a, n * n),
        n,
        singular_tol,
        slice::from_raw_parts_mut(inv_out, n * n),
    ) {
        Ok(()) => STATUS_OK,
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_invert_sparse_csr_f64(
    n: usize,
    indptr: *const usize,
    indices: *const usize,
    data: *const f64,
    nnz: usize,
    singular_tol: f64,
    zero_tol: f64,
    num_threads: usize,
    out: *mut CsrMatrixOut,
) -> c_int {
    if indptr.is_null() || out.is_null() || n == 0 || (nnz > 0 && (indices.is_null() || data.is_null())) {
        return STATUS_INVALID_ARG;
    }
    let view = CsrView {
        nrows: n,
        ncols: n,
        indptr: slice::from_raw_parts(indptr, n + 1),
        indices: if nnz == 0 {
            &[]
        } else {
            slice::from_raw_parts(indices, nnz)
        },
        data: if nnz == 0 {
            &[]
        } else {
            slice::from_raw_parts(data, nnz)
        },
    };
    match invert_sparse_csr_parallel(view, singular_tol, zero_tol, num_threads) {
        Ok(csr) => {
            csr_matrix_into_out(csr, &mut *out);
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_diagonalize_f64(
    a: *const f64,
    n: usize,
    singular_tol: f64,
    eigvals_out: *mut Complex64,
    eigvecs_out: *mut Complex64,
    eigvecs_inv_out: *mut Complex64,
) -> c_int {
    if a.is_null()
        || eigvals_out.is_null()
        || eigvecs_out.is_null()
        || eigvecs_inv_out.is_null()
        || n == 0
    {
        return STATUS_INVALID_ARG;
    }
    match diagonalize_f64(
        slice::from_raw_parts(a, n * n),
        n,
        singular_tol,
        slice::from_raw_parts_mut(eigvals_out, n),
        slice::from_raw_parts_mut(eigvecs_out, n * n),
        slice::from_raw_parts_mut(eigvecs_inv_out, n * n),
    ) {
        Ok(()) => STATUS_OK,
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_diagonalize_c64(
    a: *const Complex64,
    n: usize,
    singular_tol: f64,
    eigvals_out: *mut Complex64,
    eigvecs_out: *mut Complex64,
    eigvecs_inv_out: *mut Complex64,
) -> c_int {
    if a.is_null()
        || eigvals_out.is_null()
        || eigvecs_out.is_null()
        || eigvecs_inv_out.is_null()
        || n == 0
    {
        return STATUS_INVALID_ARG;
    }
    match diagonalize_c64(
        slice::from_raw_parts(a, n * n),
        n,
        singular_tol,
        slice::from_raw_parts_mut(eigvals_out, n),
        slice::from_raw_parts_mut(eigvecs_out, n * n),
        slice::from_raw_parts_mut(eigvecs_inv_out, n * n),
    ) {
        Ok(()) => STATUS_OK,
        Err(code) => code,
    }
}

fn wrap_rhs_cb(cb: RhsCallback) -> impl Fn(&[f64], f64, &mut [f64]) -> Result<(), c_int> + Sync {
    move |y: &[f64], t: f64, dy: &mut [f64]| {
        let rc = cb(y.as_ptr(), t, dy.as_mut_ptr(), y.len());
        if rc == STATUS_OK {
            Ok(())
        } else {
            Err(STATUS_CALLBACK_ERROR)
        }
    }
}

fn wrap_jac_cb(cb: JacCallback) -> impl Fn(&[f64], f64, &mut [f64]) -> Result<(), c_int> {
    move |y: &[f64], t: f64, jac: &mut [f64]| {
        let rc = cb(y.as_ptr(), t, jac.as_mut_ptr(), y.len());
        if rc == STATUS_OK {
            Ok(())
        } else {
            Err(STATUS_CALLBACK_ERROR)
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_explicit_euler_step(
    rhs_cb: RhsCallback,
    y_in: *const f64,
    n: usize,
    t: f64,
    dt: f64,
    y_out: *mut f64,
) -> c_int {
    if y_in.is_null() || y_out.is_null() || n == 0 {
        return STATUS_INVALID_ARG;
    }
    let rhs = wrap_rhs_cb(rhs_cb);
    match explicit_euler_step_fn(&rhs, slice::from_raw_parts(y_in, n), t, dt) {
        Ok(next) => {
            slice::from_raw_parts_mut(y_out, n).copy_from_slice(&next);
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_midpoint_step(
    rhs_cb: RhsCallback,
    y_in: *const f64,
    n: usize,
    t: f64,
    dt: f64,
    y_out: *mut f64,
) -> c_int {
    if y_in.is_null() || y_out.is_null() || n == 0 {
        return STATUS_INVALID_ARG;
    }
    let rhs = wrap_rhs_cb(rhs_cb);
    match midpoint_step_fn(&rhs, slice::from_raw_parts(y_in, n), t, dt) {
        Ok(next) => {
            slice::from_raw_parts_mut(y_out, n).copy_from_slice(&next);
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_rk4_step(
    rhs_cb: RhsCallback,
    y_in: *const f64,
    n: usize,
    t: f64,
    dt: f64,
    y_out: *mut f64,
) -> c_int {
    if y_in.is_null() || y_out.is_null() || n == 0 {
        return STATUS_INVALID_ARG;
    }
    let rhs = wrap_rhs_cb(rhs_cb);
    match rk4_step_fn(&rhs, slice::from_raw_parts(y_in, n), t, dt) {
        Ok(next) => {
            slice::from_raw_parts_mut(y_out, n).copy_from_slice(&next);
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_implicit_euler_step(
    rhs_cb: RhsCallback,
    jac_cb: Option<JacCallback>,
    y_in: *const f64,
    n: usize,
    t: f64,
    dt: f64,
    tol: f64,
    max_iter: usize,
    fd_eps: f64,
    y_out: *mut f64,
) -> c_int {
    if y_in.is_null() || y_out.is_null() || n == 0 {
        return STATUS_INVALID_ARG;
    }
    let rhs = wrap_rhs_cb(rhs_cb);
    let jac_wrapped = jac_cb.map(wrap_jac_cb);
    let res = implicit_euler_step_fn(
        &rhs,
        jac_wrapped.as_ref(),
        slice::from_raw_parts(y_in, n),
        t,
        dt,
        tol,
        max_iter,
        fd_eps,
    );
    match res {
        Ok(next) => {
            slice::from_raw_parts_mut(y_out, n).copy_from_slice(&next);
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_time_grid_len(
    t_start: f64,
    t_end: f64,
    dt: f64,
    len_out: *mut usize,
) -> c_int {
    if len_out.is_null() {
        return STATUS_INVALID_ARG;
    }
    match compute_time_grid(t_start, t_end, dt) {
        Ok(times) => {
            *len_out = times.len();
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_solve_ode(
    rhs_cb: RhsCallback,
    jac_cb: Option<JacCallback>,
    y0: *const f64,
    n: usize,
    t_start: f64,
    t_end: f64,
    dt: f64,
    method: c_int,
    implicit_tol: f64,
    implicit_max_iter: usize,
    fd_eps: f64,
    n_points: usize,
    t_out: *mut f64,
    y_out: *mut f64,
) -> c_int {
    if y0.is_null() || t_out.is_null() || y_out.is_null() || n == 0 || n_points == 0 {
        return STATUS_INVALID_ARG;
    }
    let rhs = wrap_rhs_cb(rhs_cb);
    let jac_wrapped = jac_cb.map(wrap_jac_cb);
    match solve_ode_fn(
        &rhs,
        jac_wrapped.as_ref(),
        slice::from_raw_parts(y0, n),
        t_start,
        t_end,
        dt,
        method,
        implicit_tol,
        implicit_max_iter,
        fd_eps,
    ) {
        Ok((times, history)) => {
            if times.len() != n_points {
                return STATUS_INVALID_ARG;
            }
            slice::from_raw_parts_mut(t_out, n_points).copy_from_slice(&times);
            slice::from_raw_parts_mut(y_out, n_points * n).copy_from_slice(&history);
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_solve_ode_pde_csr(
    n: usize,
    indptr: *const usize,
    indices: *const usize,
    data: *const f64,
    nnz: usize,
    rhs_cb: Option<RhsCallback>,
    jac_cb: Option<JacCallback>,
    y0: *const f64,
    t_start: f64,
    t_end: f64,
    dt: f64,
    method: c_int,
    implicit_tol: f64,
    implicit_max_iter: usize,
    fd_eps: f64,
    num_threads: usize,
    n_points: usize,
    t_out: *mut f64,
    y_out: *mut f64,
) -> c_int {
    if indptr.is_null()
        || y0.is_null()
        || t_out.is_null()
        || y_out.is_null()
        || n == 0
        || n_points == 0
        || (nnz > 0 && (indices.is_null() || data.is_null()))
    {
        return STATUS_INVALID_ARG;
    }
    let view = CsrView {
        nrows: n,
        ncols: n,
        indptr: slice::from_raw_parts(indptr, n + 1),
        indices: if nnz == 0 {
            &[]
        } else {
            slice::from_raw_parts(indices, nnz)
        },
        data: if nnz == 0 {
            &[]
        } else {
            slice::from_raw_parts(data, nnz)
        },
    };
    let rhs_wrapped = rhs_cb.map(wrap_rhs_cb);
    let jac_wrapped = jac_cb.map(wrap_jac_cb);
    match solve_ode_pde_csr_fn(
        view,
        rhs_wrapped.as_ref(),
        jac_wrapped.as_ref(),
        slice::from_raw_parts(y0, n),
        t_start,
        t_end,
        dt,
        method,
        implicit_tol,
        implicit_max_iter,
        fd_eps,
        num_threads,
    ) {
        Ok((times, history)) => {
            if times.len() != n_points {
                return STATUS_INVALID_ARG;
            }
            slice::from_raw_parts_mut(t_out, n_points).copy_from_slice(&times);
            slice::from_raw_parts_mut(y_out, n_points * n).copy_from_slice(&history);
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_solve_ode_pde_batch_csr_parallel(
    n: usize,
    indptr: *const usize,
    indices: *const usize,
    data: *const f64,
    nnz: usize,
    y0_batch: *const f64,
    batch_size: usize,
    t_start: f64,
    t_end: f64,
    dt: f64,
    method: c_int,
    num_threads: usize,
    n_points: usize,
    t_out: *mut f64,
    y_out: *mut f64,
) -> c_int {
    if indptr.is_null()
        || y0_batch.is_null()
        || t_out.is_null()
        || y_out.is_null()
        || n == 0
        || batch_size == 0
        || n_points == 0
        || (nnz > 0 && (indices.is_null() || data.is_null()))
    {
        return STATUS_INVALID_ARG;
    }
    let view = CsrView {
        nrows: n,
        ncols: n,
        indptr: slice::from_raw_parts(indptr, n + 1),
        indices: if nnz == 0 {
            &[]
        } else {
            slice::from_raw_parts(indices, nnz)
        },
        data: if nnz == 0 {
            &[]
        } else {
            slice::from_raw_parts(data, nnz)
        },
    };
    match solve_ode_pde_csr_batch_parallel(
        view,
        slice::from_raw_parts(y0_batch, batch_size * n),
        batch_size,
        t_start,
        t_end,
        dt,
        method,
        num_threads,
    ) {
        Ok((times, histories)) => {
            if times.len() != n_points {
                return STATUS_INVALID_ARG;
            }
            slice::from_raw_parts_mut(t_out, n_points).copy_from_slice(&times);
            slice::from_raw_parts_mut(y_out, batch_size * n_points * n).copy_from_slice(&histories);
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_csr_matvec_parallel(
    nrows: usize,
    ncols: usize,
    indptr: *const usize,
    indices: *const usize,
    data: *const f64,
    nnz: usize,
    x: *const f64,
    y_out: *mut f64,
    num_threads: usize,
) -> c_int {
    if indptr.is_null()
        || x.is_null()
        || y_out.is_null()
        || nrows == 0
        || ncols == 0
        || (nnz > 0 && (indices.is_null() || data.is_null()))
    {
        return STATUS_INVALID_ARG;
    }
    let view = CsrView {
        nrows,
        ncols,
        indptr: slice::from_raw_parts(indptr, nrows + 1),
        indices: if nnz == 0 {
            &[]
        } else {
            slice::from_raw_parts(indices, nnz)
        },
        data: if nnz == 0 {
            &[]
        } else {
            slice::from_raw_parts(data, nnz)
        },
    };
    match csr_matvec_parallel(
        view,
        slice::from_raw_parts(x, ncols),
        slice::from_raw_parts_mut(y_out, nrows),
        num_threads,
    ) {
        Ok(()) => STATUS_OK,
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_csr_solve_cg_parallel(
    n: usize,
    indptr: *const usize,
    indices: *const usize,
    data: *const f64,
    nnz: usize,
    b: *const f64,
    x_inout: *mut f64,
    tol: f64,
    max_iter: usize,
    num_threads: usize,
    iters_out: *mut usize,
) -> c_int {
    if indptr.is_null()
        || b.is_null()
        || x_inout.is_null()
        || n == 0
        || (nnz > 0 && (indices.is_null() || data.is_null()))
    {
        return STATUS_INVALID_ARG;
    }
    let view = CsrView {
        nrows: n,
        ncols: n,
        indptr: slice::from_raw_parts(indptr, n + 1),
        indices: if nnz == 0 {
            &[]
        } else {
            slice::from_raw_parts(indices, nnz)
        },
        data: if nnz == 0 {
            &[]
        } else {
            slice::from_raw_parts(data, nnz)
        },
    };
    match csr_solve_cg_parallel(
        view,
        slice::from_raw_parts(b, n),
        slice::from_raw_parts_mut(x_inout, n),
        tol,
        max_iter,
        num_threads,
    ) {
        Ok(iters) => {
            if !iters_out.is_null() {
                *iters_out = iters;
            }
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_csr_solve_bicgstab_parallel(
    n: usize,
    indptr: *const usize,
    indices: *const usize,
    data: *const f64,
    nnz: usize,
    b: *const f64,
    x_inout: *mut f64,
    tol: f64,
    max_iter: usize,
    num_threads: usize,
    iters_out: *mut usize,
) -> c_int {
    if indptr.is_null()
        || b.is_null()
        || x_inout.is_null()
        || n == 0
        || (nnz > 0 && (indices.is_null() || data.is_null()))
    {
        return STATUS_INVALID_ARG;
    }
    let view = CsrView {
        nrows: n,
        ncols: n,
        indptr: slice::from_raw_parts(indptr, n + 1),
        indices: if nnz == 0 {
            &[]
        } else {
            slice::from_raw_parts(indices, nnz)
        },
        data: if nnz == 0 {
            &[]
        } else {
            slice::from_raw_parts(data, nnz)
        },
    };
    match csr_solve_bicgstab_parallel(
        view,
        slice::from_raw_parts(b, n),
        slice::from_raw_parts_mut(x_inout, n),
        tol,
        max_iter,
        num_threads,
    ) {
        Ok(iters) => {
            if !iters_out.is_null() {
                *iters_out = iters;
            }
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_csr_lu_solve_multi_rhs_parallel(
    n: usize,
    indptr: *const usize,
    indices: *const usize,
    data: *const f64,
    nnz: usize,
    b_cols: *const f64,
    nrhs: usize,
    singular_tol: f64,
    num_threads: usize,
    x_cols_out: *mut f64,
) -> c_int {
    if indptr.is_null()
        || b_cols.is_null()
        || x_cols_out.is_null()
        || n == 0
        || nrhs == 0
        || (nnz > 0 && (indices.is_null() || data.is_null()))
    {
        return STATUS_INVALID_ARG;
    }
    let view = CsrView {
        nrows: n,
        ncols: n,
        indptr: slice::from_raw_parts(indptr, n + 1),
        indices: if nnz == 0 {
            &[]
        } else {
            slice::from_raw_parts(indices, nnz)
        },
        data: if nnz == 0 {
            &[]
        } else {
            slice::from_raw_parts(data, nnz)
        },
    };
    let lu = match SparseLU::factorize(view, singular_tol) {
        Ok(fac) => fac,
        Err(code) => return code,
    };
    match lu.solve_multi_rhs_parallel(slice::from_raw_parts(b_cols, n * nrhs), nrhs, num_threads) {
        Ok(sol) => {
            slice::from_raw_parts_mut(x_cols_out, n * nrhs).copy_from_slice(&sol);
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_fd_jacobian_parallel(
    rhs_cb: RhsCallback,
    y: *const f64,
    n: usize,
    t: f64,
    fd_eps: f64,
    num_threads: usize,
    jac_out: *mut f64,
) -> c_int {
    if y.is_null() || jac_out.is_null() || n == 0 {
        return STATUS_INVALID_ARG;
    }
    let rhs = wrap_rhs_cb(rhs_cb);
    match estimate_jacobian_parallel_fn(
        &rhs,
        slice::from_raw_parts(y, n),
        t,
        None,
        fd_eps,
        num_threads,
    ) {
        Ok(jac) => {
            slice::from_raw_parts_mut(jac_out, n * n).copy_from_slice(&jac);
            STATUS_OK
        }
        Err(code) => code,
    }
}


// ===========================================================================
// LAYER 2: Primitive Matrix Transformations
// ===========================================================================

pub const DEFAULT_BARNES_HUT_THETA: f64 = 0.5;
pub const DEFAULT_OCTREE_MAX_LEAF_SIZE: usize = 1;
const MAX_OCTREE_DEPTH: usize = 32;
const TRANSPOSE_TILE_SIZE: usize = 32;

pub const POTENTIAL_YUKAWA: c_int = 0;
pub const POTENTIAL_LENNARD_JONES: c_int = 1;
pub const POTENTIAL_SOFT_COULOMB: c_int = 2;

/// Dense matrix multiplication `C = A * B` (`m x k` by `k x n`), row-major, multicore.
pub fn matmul_dense_f64(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
    num_threads: usize,
    c_out: &mut [f64],
) -> Result<(), c_int> {
    if m == 0 || k == 0 || n == 0 || a.len() < m * k || b.len() < k * n || c_out.len() < m * n {
        return Err(STATUS_INVALID_ARG);
    }
    let work = m.saturating_mul(n);
    let threads = if work < 4096 {
        1
    } else {
        resolve_thread_count(num_threads, m)
    };

    let compute_rows = |row_start: usize, out_slice: &mut [f64]| {
        out_slice.fill(0.0);
        let local_rows = out_slice.len() / n;
        for lr in 0..local_rows {
            let a_row = &a[(row_start + lr) * k..(row_start + lr + 1) * k];
            let c_row = &mut out_slice[lr * n..(lr + 1) * n];
            for p in 0..k {
                let a_val = a_row[p];
                if a_val == 0.0 {
                    continue;
                }
                let b_row = &b[p * n..(p + 1) * n];
                for j in 0..n {
                    c_row[j] += a_val * b_row[j];
                }
            }
        }
    };

    if threads == 1 {
        compute_rows(0, &mut c_out[..m * n]);
    } else {
        let chunk_rows = m.div_ceil(threads);
        thread::scope(|scope| {
            for (chunk_idx, out_chunk) in c_out[..m * n].chunks_mut(chunk_rows * n).enumerate() {
                let row_start = chunk_idx * chunk_rows;
                scope.spawn(move || compute_rows(row_start, out_chunk));
            }
        });
    }
    Ok(())
}

/// Cache-friendly tiled transpose `out = A^T` for row-major `nrows x ncols` matrix `A`.
pub fn transpose_dense_f64(
    a: &[f64],
    nrows: usize,
    ncols: usize,
    out: &mut [f64],
) -> Result<(), c_int> {
    if nrows == 0 || ncols == 0 || a.len() < nrows * ncols || out.len() < nrows * ncols {
        return Err(STATUS_INVALID_ARG);
    }
    let mut r0 = 0usize;
    while r0 < nrows {
        let r_end = (r0 + TRANSPOSE_TILE_SIZE).min(nrows);
        let mut c0 = 0usize;
        while c0 < ncols {
            let c_end = (c0 + TRANSPOSE_TILE_SIZE).min(ncols);
            for r in r0..r_end {
                let src_row = r * ncols;
                for c in c0..c_end {
                    out[c * nrows + r] = a[src_row + c];
                }
            }
            c0 = c_end;
        }
        r0 = r_end;
    }
    Ok(())
}

/// Build a 3x3 rotation matrix in SO(3) via Rodrigues' formula `R(u_hat, angle_rad)`.
///
/// `R = I + sin(theta) [u_hat]_x + (1 - cos(theta)) [u_hat]_x^2`.
pub fn rotation_matrix_3d(axis: [f64; 3], angle_rad: f64) -> Result<[f64; 9], c_int> {
    if !angle_rad.is_finite() || !axis.iter().all(|v| v.is_finite()) {
        return Err(STATUS_INVALID_ARG);
    }
    let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if norm == 0.0 {
        if angle_rad == 0.0 {
            return Ok([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        }
        return Err(STATUS_INVALID_ARG);
    }

    let ux = axis[0] / norm;
    let uy = axis[1] / norm;
    let uz = axis[2] / norm;
    let c = angle_rad.cos();
    let s = angle_rad.sin();
    let omc = 1.0 - c;

    Ok([
        c + ux * ux * omc,
        ux * uy * omc - uz * s,
        ux * uz * omc + uy * s,
        uy * ux * omc + uz * s,
        c + uy * uy * omc,
        uy * uz * omc - ux * s,
        uz * ux * omc - uy * s,
        uz * uy * omc + ux * s,
        c + uz * uz * omc,
    ])
}

/// Build a 4x4 homogeneous affine matrix `T = [[R * diag(scale), translation], [0, 1]]`.
///
/// Reuses `rotation_matrix_3d` internally.
pub fn affine_matrix_3d(
    scale: [f64; 3],
    axis: [f64; 3],
    angle_rad: f64,
    translation: [f64; 3],
) -> Result<[f64; 16], c_int> {
    if !scale.iter().all(|v| v.is_finite()) || !translation.iter().all(|v| v.is_finite()) {
        return Err(STATUS_INVALID_ARG);
    }
    let rot = rotation_matrix_3d(axis, angle_rad)?;
    Ok([
        rot[0] * scale[0],
        rot[1] * scale[1],
        rot[2] * scale[2],
        translation[0],
        rot[3] * scale[0],
        rot[4] * scale[1],
        rot[5] * scale[2],
        translation[1],
        rot[6] * scale[0],
        rot[7] * scale[1],
        rot[8] * scale[2],
        translation[2],
        0.0,
        0.0,
        0.0,
        1.0,
    ])
}

/// Apply a 4x4 homogeneous affine matrix `T` to `n_points` 3D points in parallel.
///
/// `points` and `out_points` are row-major `(n_points, 3)` buffers.
pub fn apply_affine_3d_parallel(
    transform: &[f64; 16],
    points: &[f64],
    n_points: usize,
    num_threads: usize,
    out_points: &mut [f64],
) -> Result<(), c_int> {
    if n_points == 0 || points.len() < n_points * 3 || out_points.len() < n_points * 3 {
        return Err(STATUS_INVALID_ARG);
    }
    let threads = resolve_thread_count(num_threads, n_points);

    let transform_slice = |src: &[f64], dst: &mut [f64]| {
        let count = dst.len() / 3;
        for i in 0..count {
            let x = src[3 * i];
            let y = src[3 * i + 1];
            let z = src[3 * i + 2];
            dst[3 * i] = transform[0] * x + transform[1] * y + transform[2] * z + transform[3];
            dst[3 * i + 1] = transform[4] * x + transform[5] * y + transform[6] * z + transform[7];
            dst[3 * i + 2] =
                transform[8] * x + transform[9] * y + transform[10] * z + transform[11];
        }
    };

    if threads == 1 {
        transform_slice(&points[..n_points * 3], &mut out_points[..n_points * 3]);
    } else {
        let chunk_pts = n_points.div_ceil(threads);
        thread::scope(|scope| {
            for (chunk_idx, out_chunk) in out_points[..n_points * 3]
                .chunks_mut(chunk_pts * 3)
                .enumerate()
            {
                let start = chunk_idx * chunk_pts;
                let count = out_chunk.len() / 3;
                let in_chunk = &points[start * 3..(start + count) * 3];
                scope.spawn(move || transform_slice(in_chunk, out_chunk));
            }
        });
    }
    Ok(())
}

/// Minimum-image displacement `delta` along one axis when periodic box length `len > 0`.
#[inline]
fn wrap_displacement(delta: f64, box_len: f64) -> f64 {
    if box_len > 0.0 {
        delta - box_len * (delta / box_len).round()
    } else {
        delta
    }
}

/// Pairwise Euclidean distance matrix `D[i, j] = ||x_i - y_j||_2` (optional periodic box).
pub fn pairwise_distances_parallel(
    x: &[f64],
    nx: usize,
    y: &[f64],
    ny: usize,
    dim: usize,
    box_lengths: Option<&[f64]>,
    num_threads: usize,
    dist_out: &mut [f64],
) -> Result<(), c_int> {
    if nx == 0
        || ny == 0
        || dim == 0
        || x.len() < nx * dim
        || y.len() < ny * dim
        || dist_out.len() < nx * ny
    {
        return Err(STATUS_INVALID_ARG);
    }
    if let Some(bl) = box_lengths {
        if bl.len() < dim || bl[..dim].iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(STATUS_INVALID_ARG);
        }
    }

    let threads = resolve_thread_count(num_threads, nx);
    let compute_rows = |row_start: usize, out_chunk: &mut [f64]| {
        let local_nx = out_chunk.len() / ny;
        for lr in 0..local_nx {
            let xi = &x[(row_start + lr) * dim..(row_start + lr + 1) * dim];
            let out_row = &mut out_chunk[lr * ny..(lr + 1) * ny];
            for j in 0..ny {
                let yj = &y[j * dim..(j + 1) * dim];
                let mut sq = 0.0_f64;
                if let Some(bl) = box_lengths {
                    for d in 0..dim {
                        let diff = wrap_displacement(xi[d] - yj[d], bl[d]);
                        sq += diff * diff;
                    }
                } else {
                    for d in 0..dim {
                        let diff = xi[d] - yj[d];
                        sq += diff * diff;
                    }
                }
                out_row[j] = sq.sqrt();
            }
        }
    };

    if threads == 1 {
        compute_rows(0, &mut dist_out[..nx * ny]);
    } else {
        let chunk_rows = nx.div_ceil(threads);
        thread::scope(|scope| {
            for (chunk_idx, out_chunk) in dist_out[..nx * ny]
                .chunks_mut(chunk_rows * ny)
                .enumerate()
            {
                let row_start = chunk_idx * chunk_rows;
                scope.spawn(move || compute_rows(row_start, out_chunk));
            }
        });
    }
    Ok(())
}

// ===========================================================================
// LAYER 3: Primitive Graph and Spatial Tree Algorithms (CSR Graph)
// ===========================================================================

#[derive(Clone, Copy, Debug)]
struct OrderedF64(f64);

impl PartialEq for OrderedF64 {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for OrderedF64 {}

impl PartialOrd for OrderedF64 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedF64 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

fn validate_graph_csr(
    num_nodes: usize,
    indptr: &[usize],
    indices: &[usize],
) -> Result<usize, c_int> {
    if num_nodes == 0 || indptr.len() != num_nodes + 1 {
        return Err(STATUS_INVALID_ARG);
    }
    let nnz = indptr[num_nodes];
    if indices.len() < nnz {
        return Err(STATUS_INVALID_ARG);
    }
    for u in 0..num_nodes {
        let start = indptr[u];
        let end = indptr[u + 1];
        if start > end || end > nnz {
            return Err(STATUS_INVALID_ARG);
        }
        for &v in &indices[start..end] {
            if v >= num_nodes {
                return Err(STATUS_INVALID_ARG);
            }
        }
    }
    Ok(nnz)
}

/// Breadth-First Search (BFS) on a CSR graph from `source`.
///
/// Returns `(visit_order, distances, parents)` where unreachable nodes have
/// distance `-1` and parent `-1`.
pub fn graph_bfs_fn(
    num_nodes: usize,
    indptr: &[usize],
    indices: &[usize],
    source: usize,
) -> Result<(Vec<usize>, Vec<i64>, Vec<i64>), c_int> {
    validate_graph_csr(num_nodes, indptr, indices)?;
    if source >= num_nodes {
        return Err(STATUS_INVALID_ARG);
    }

    let mut dist = vec![-1_i64; num_nodes];
    let mut parent = vec![-1_i64; num_nodes];
    let mut order = Vec::with_capacity(num_nodes);
    let mut queue = VecDeque::new();

    dist[source] = 0;
    queue.push_back(source);

    while let Some(u) = queue.pop_front() {
        order.push(u);
        let next_d = dist[u] + 1;
        for &v in &indices[indptr[u]..indptr[u + 1]] {
            if dist[v] == -1 {
                dist[v] = next_d;
                parent[v] = u as i64;
                queue.push_back(v);
            }
        }
    }

    Ok((order, dist, parent))
}

/// Iterative Depth-First Search (DFS) on a CSR graph from `source`.
///
/// Returns `(preorder, postorder, parents)`. Directly reused by `Octree::build`
/// for bottom-up postorder multipole aggregation.
pub fn graph_dfs_fn(
    num_nodes: usize,
    indptr: &[usize],
    indices: &[usize],
    source: usize,
) -> Result<(Vec<usize>, Vec<usize>, Vec<i64>), c_int> {
    validate_graph_csr(num_nodes, indptr, indices)?;
    if source >= num_nodes {
        return Err(STATUS_INVALID_ARG);
    }

    let mut visited = vec![false; num_nodes];
    let mut parent = vec![-1_i64; num_nodes];
    let mut preorder = Vec::with_capacity(num_nodes);
    let mut postorder = Vec::with_capacity(num_nodes);
    // Stack holds `(node, next_edge_index)` so postorder emits after all children finish.
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(num_nodes);

    visited[source] = true;
    preorder.push(source);
    stack.push((source, indptr[source]));

    while let Some((u, edge_idx)) = stack.last_mut() {
        let u_node = *u;
        let end = indptr[u_node + 1];
        if *edge_idx < end {
            let v = indices[*edge_idx];
            *edge_idx += 1;
            if !visited[v] {
                visited[v] = true;
                parent[v] = u_node as i64;
                preorder.push(v);
                stack.push((v, indptr[v]));
            }
        } else {
            postorder.push(u_node);
            stack.pop();
        }
    }

    Ok((preorder, postorder, parent))
}

/// Connected components of an undirected CSR graph (reuses `graph_bfs_fn`).
pub fn graph_connected_components_fn(
    num_nodes: usize,
    indptr: &[usize],
    indices: &[usize],
) -> Result<(usize, Vec<usize>), c_int> {
    validate_graph_csr(num_nodes, indptr, indices)?;
    let mut labels = vec![usize::MAX; num_nodes];
    let mut num_components = 0usize;

    for start in 0..num_nodes {
        if labels[start] != usize::MAX {
            continue;
        }
        let (order, _, _) = graph_bfs_fn(num_nodes, indptr, indices, start)?;
        for node in order {
            labels[node] = num_components;
        }
        num_components += 1;
    }

    Ok((num_components, labels))
}

/// Single-source shortest paths on a non-negative weighted CSR graph (Dijkstra).
pub fn graph_dijkstra_fn(
    num_nodes: usize,
    indptr: &[usize],
    indices: &[usize],
    weights: &[f64],
    source: usize,
) -> Result<(Vec<f64>, Vec<i64>), c_int> {
    let nnz = validate_graph_csr(num_nodes, indptr, indices)?;
    if source >= num_nodes || weights.len() < nnz {
        return Err(STATUS_INVALID_ARG);
    }
    if weights[..nnz].iter().any(|&w| !w.is_finite() || w < 0.0) {
        return Err(STATUS_INVALID_ARG);
    }

    let mut dist = vec![f64::INFINITY; num_nodes];
    let mut parent = vec![-1_i64; num_nodes];
    let mut heap: BinaryHeap<Reverse<(OrderedF64, usize)>> = BinaryHeap::new();

    dist[source] = 0.0;
    heap.push(Reverse((OrderedF64(0.0), source)));

    while let Some(Reverse((OrderedF64(d), u))) = heap.pop() {
        if d > dist[u] {
            continue;
        }
        for idx in indptr[u]..indptr[u + 1] {
            let v = indices[idx];
            let cand = d + weights[idx];
            if cand < dist[v] {
                dist[v] = cand;
                parent[v] = u as i64;
                heap.push(Reverse((OrderedF64(cand), v)));
            }
        }
    }

    Ok((dist, parent))
}

/// Build an exact 3D radius neighbor graph (`0 < r_ij <= cutoff`) via spatial cell hashing.
///
/// Reuses `affine_matrix_3d` and `apply_affine_3d_parallel` to map particle positions
/// into cell coordinates, then searches the 27 neighboring cells in parallel.
pub fn build_radius_graph_parallel(
    positions: &[f64],
    n_particles: usize,
    cutoff: f64,
    box_lengths: Option<[f64; 3]>,
    num_threads: usize,
) -> Result<CsrMatrix, c_int> {
    if n_particles == 0
        || positions.len() < n_particles * 3
        || !cutoff.is_finite()
        || cutoff <= 0.0
    {
        return Err(STATUS_INVALID_ARG);
    }
    if let Some(bl) = box_lengths {
        if bl.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(STATUS_INVALID_ARG);
        }
    }

    // Prepare coordinates and spatial cell mapping via affine transformation.
    let mut wrapped_pos = positions[..n_particles * 3].to_vec();
    let mut min_c = [f64::INFINITY; 3];
    let mut periodic_cells = [0_i64; 3];
    let mut inv_cell_width = [1.0 / cutoff; 3];

    if let Some(bl) = box_lengths {
        for d in 0..3 {
            if bl[d] > 0.0 {
                let n_cells = ((bl[d] / cutoff).floor() as i64).max(1);
                periodic_cells[d] = n_cells;
                inv_cell_width[d] = (n_cells as f64) / bl[d];
                min_c[d] = 0.0;
                for i in 0..n_particles {
                    wrapped_pos[3 * i + d] = wrapped_pos[3 * i + d].rem_euclid(bl[d]);
                }
            }
        }
    }

    for i in 0..n_particles {
        for d in 0..3 {
            if periodic_cells[d] == 0 {
                min_c[d] = min_c[d].min(wrapped_pos[3 * i + d]);
            }
        }
    }

    let translation = [
        -min_c[0] * inv_cell_width[0],
        -min_c[1] * inv_cell_width[1],
        -min_c[2] * inv_cell_width[2],
    ];
    let cell_transform = affine_matrix_3d(inv_cell_width, [0.0, 0.0, 1.0], 0.0, translation)?;
    let mut scaled_coords = vec![0.0_f64; n_particles * 3];
    apply_affine_3d_parallel(
        &cell_transform,
        &wrapped_pos,
        n_particles,
        num_threads,
        &mut scaled_coords,
    )?;

    // Assign particles to 3D cell keys.
    let mut cell_keys = vec![(0_i64, 0_i64, 0_i64); n_particles];
    let mut cell_map: HashMap<(i64, i64, i64), Vec<usize>> = HashMap::new();
    for i in 0..n_particles {
        let mut c = [0_i64; 3];
        for d in 0..3 {
            let idx = scaled_coords[3 * i + d].floor() as i64;
            c[d] = if periodic_cells[d] > 0 {
                idx.rem_euclid(periodic_cells[d])
            } else {
                idx
            };
        }
        let key = (c[0], c[1], c[2]);
        cell_keys[i] = key;
        cell_map.entry(key).or_default().push(i);
    }

    let cutoff_sq = cutoff * cutoff;
    let bl_arr = box_lengths.unwrap_or([0.0, 0.0, 0.0]);

    let unique_offsets = |axis_cells: i64| -> Vec<i64> {
        if axis_cells == 1 {
            vec![0]
        } else if axis_cells == 2 {
            vec![0, 1]
        } else {
            vec![-1, 0, 1]
        }
    };
    let dx_opts = unique_offsets(periodic_cells[0]);
    let dy_opts = unique_offsets(periodic_cells[1]);
    let dz_opts = unique_offsets(periodic_cells[2]);

    let find_neighbors_for_range = |start: usize, end: usize| -> Vec<Vec<(usize, f64)>> {
        let mut rows = Vec::with_capacity(end - start);
        for i in start..end {
            let (cx, cy, cz) = cell_keys[i];
            let xi = wrapped_pos[3 * i];
            let yi = wrapped_pos[3 * i + 1];
            let zi = wrapped_pos[3 * i + 2];
            let mut neighbors = Vec::new();

            for &dx in &dx_opts {
                let nx = if periodic_cells[0] > 0 {
                    (cx + dx).rem_euclid(periodic_cells[0])
                } else {
                    cx + dx
                };
                for &dy in &dy_opts {
                    let ny = if periodic_cells[1] > 0 {
                        (cy + dy).rem_euclid(periodic_cells[1])
                    } else {
                        cy + dy
                    };
                    for &dz in &dz_opts {
                        let nz = if periodic_cells[2] > 0 {
                            (cz + dz).rem_euclid(periodic_cells[2])
                        } else {
                            cz + dz
                        };
                        if let Some(bucket) = cell_map.get(&(nx, ny, nz)) {
                            for &j in bucket {
                                if j == i {
                                    continue;
                                }
                                let rx = wrap_displacement(xi - wrapped_pos[3 * j], bl_arr[0]);
                                let ry = wrap_displacement(yi - wrapped_pos[3 * j + 1], bl_arr[1]);
                                let rz = wrap_displacement(zi - wrapped_pos[3 * j + 2], bl_arr[2]);
                                let r2 = rx * rx + ry * ry + rz * rz;
                                if r2 <= cutoff_sq && r2 > 0.0 {
                                    neighbors.push((j, r2.sqrt()));
                                }
                            }
                        }
                    }
                }
            }
            neighbors.sort_unstable_by_key(|&(j, _)| j);
            rows.push(neighbors);
        }
        rows
    };

    let threads = resolve_thread_count(num_threads, n_particles);
    let row_chunks: Vec<Vec<Vec<(usize, f64)>>> = if threads == 1 {
        vec![find_neighbors_for_range(0, n_particles)]
    } else {
        let chunk = n_particles.div_ceil(threads);
        let mut out = Vec::with_capacity(threads);
        thread::scope(|scope| {
            let mut handles = Vec::new();
            let mut start = 0usize;
            while start < n_particles {
                let end = (start + chunk).min(n_particles);
                handles.push(scope.spawn(move || find_neighbors_for_range(start, end)));
                start = end;
            }
            for h in handles {
                out.push(h.join().unwrap_or_default());
            }
        });
        out
    };

    let mut indptr = Vec::with_capacity(n_particles + 1);
    let mut indices = Vec::new();
    let mut data = Vec::new();
    indptr.push(0);
    for chunk in row_chunks {
        for row in chunk {
            for (j, dist) in row {
                indices.push(j);
                data.push(dist);
            }
            indptr.push(indices.len());
        }
    }

    Ok(CsrMatrix {
        nrows: n_particles,
        ncols: n_particles,
        indptr,
        indices,
        data,
    })
}

// ---------------------------------------------------------------------------
// 3D Octree Graph with Postorder-DFS Multipole Aggregation
// ---------------------------------------------------------------------------

/// 3D Octree stored explicitly as a rooted CSR tree graph (`parent -> children`)
/// together with per-node geometry and multipole expansions `(M, p, Q)`.
pub struct Octree {
    pub num_nodes: usize,
    /// CSR child adjacency (`parent -> children`), traversed by `graph_dfs_fn`.
    pub child_indptr: Vec<usize>,
    pub child_indices: Vec<usize>,
    /// Geometric cell centers `(num_nodes, 3)` and half-widths `(num_nodes,)`.
    pub cell_centers: Vec<[f64; 3]>,
    pub half_widths: Vec<f64>,
    /// Leaf particle storage (CSR-like slice into `leaf_particles` per node).
    pub leaf_indptr: Vec<usize>,
    pub leaf_particles: Vec<usize>,
    /// Multipole expansion center (absolute-charge-weighted COM inside the cell).
    pub com: Vec<[f64; 3]>,
    pub abs_weight: Vec<f64>,
    /// Monopole `M = sum(q_j)`, dipole `p = sum(q_j d_j)`, traceless quadrupole `Q` (3x3).
    pub monopole: Vec<f64>,
    pub dipole: Vec<[f64; 3]>,
    pub quadrupole: Vec<[f64; 9]>,
}

#[repr(C)]
#[derive(Debug)]
pub struct OctreeOut {
    pub num_nodes: usize,
    pub num_edges: usize,
    pub child_indptr: *mut usize,
    pub child_indices: *mut usize,
    pub cell_centers: *mut f64,
    pub half_widths: *mut f64,
    pub com: *mut f64,
    pub monopoles: *mut f64,
    pub dipoles: *mut f64,
    pub quadrupoles: *mut f64,
    pub leaf_counts: *mut usize,
}

impl Octree {
    /// Construct a 3D Octree over `n` particles and aggregate multipoles via `graph_dfs_fn`.
    pub fn build(
        positions: &[f64],
        charges: &[f64],
        n: usize,
        max_leaf_size: usize,
        num_threads: usize,
    ) -> Result<Self, c_int> {
        if n == 0 || max_leaf_size == 0 || positions.len() < n * 3 || charges.len() < n {
            return Err(STATUS_INVALID_ARG);
        }

        // Compute bounding cube and map into normalized [0, 1]^3 via affine transform.
        let mut min_c = [f64::INFINITY; 3];
        let mut max_c = [f64::NEG_INFINITY; 3];
        for i in 0..n {
            for d in 0..3 {
                let v = positions[3 * i + d];
                if !v.is_finite() {
                    return Err(STATUS_INVALID_ARG);
                }
                min_c[d] = min_c[d].min(v);
                max_c[d] = max_c[d].max(v);
            }
            if !charges[i].is_finite() {
                return Err(STATUS_INVALID_ARG);
            }
        }

        let root_center = [
            0.5 * (min_c[0] + max_c[0]),
            0.5 * (min_c[1] + max_c[1]),
            0.5 * (min_c[2] + max_c[2]),
        ];
        let span = (max_c[0] - min_c[0])
            .max(max_c[1] - min_c[1])
            .max(max_c[2] - min_c[2])
            .max(1e-12);
        let root_half = 0.5 * span * (1.0 + 1e-6);
        let box_width = 2.0 * root_half;
        let inv_width = 1.0 / box_width;
        let box_origin = [
            root_center[0] - root_half,
            root_center[1] - root_half,
            root_center[2] - root_half,
        ];

        // Reuse affine_matrix_3d + apply_affine_3d_parallel to verify/normalize coordinates.
        let norm_transform = affine_matrix_3d(
            [inv_width, inv_width, inv_width],
            [0.0, 0.0, 1.0],
            0.0,
            [
                -box_origin[0] * inv_width,
                -box_origin[1] * inv_width,
                -box_origin[2] * inv_width,
            ],
        )?;
        let mut norm_pos = vec![0.0_f64; n * 3];
        apply_affine_3d_parallel(&norm_transform, positions, n, num_threads, &mut norm_pos)?;

        // Top-down iterative subdivision building node geometry & adjacency lists.
        let mut cell_centers: Vec<[f64; 3]> = vec![root_center];
        let mut half_widths: Vec<f64> = vec![root_half];
        let mut children_lists: Vec<Vec<usize>> = vec![Vec::new()];
        let mut node_leaves: Vec<Vec<usize>> = vec![Vec::new()];

        // Work stack: `(node_id, depth, norm_center, norm_half, particle_indices)`.
        let all_ids: Vec<usize> = (0..n).collect();
        let mut work_stack: Vec<(usize, usize, [f64; 3], f64, Vec<usize>)> =
            vec![(0, 0, [0.5, 0.5, 0.5], 0.5, all_ids)];

        while let Some((node_id, depth, n_center, n_half, p_ids)) = work_stack.pop() {
            if p_ids.len() <= max_leaf_size || depth >= MAX_OCTREE_DEPTH {
                node_leaves[node_id] = p_ids;
                continue;
            }

            let mut octants: [Vec<usize>; 8] = Default::default();
            for &pid in &p_ids {
                let mut oct = 0usize;
                if norm_pos[3 * pid] >= n_center[0] {
                    oct |= 1;
                }
                if norm_pos[3 * pid + 1] >= n_center[1] {
                    oct |= 2;
                }
                if norm_pos[3 * pid + 2] >= n_center[2] {
                    oct |= 4;
                }
                octants[oct].push(pid);
            }

            let child_norm_half = 0.5 * n_half;
            let child_world_half = 0.5 * half_widths[node_id];
            let parent_world_center = cell_centers[node_id];

            for (oct, bucket) in octants.into_iter().enumerate() {
                if bucket.is_empty() {
                    continue;
                }
                let sx = if (oct & 1) != 0 { 1.0 } else { -1.0 };
                let sy = if (oct & 2) != 0 { 1.0 } else { -1.0 };
                let sz = if (oct & 4) != 0 { 1.0 } else { -1.0 };

                let child_id = cell_centers.len();
                cell_centers.push([
                    parent_world_center[0] + sx * child_world_half,
                    parent_world_center[1] + sy * child_world_half,
                    parent_world_center[2] + sz * child_world_half,
                ]);
                half_widths.push(child_world_half);
                children_lists.push(Vec::new());
                node_leaves.push(Vec::new());
                children_lists[node_id].push(child_id);

                work_stack.push((
                    child_id,
                    depth + 1,
                    [
                        n_center[0] + sx * child_norm_half,
                        n_center[1] + sy * child_norm_half,
                        n_center[2] + sz * child_norm_half,
                    ],
                    child_norm_half,
                    bucket,
                ));
            }
        }

        // Flatten tree edges & leaf particle indices into CSR arrays.
        let num_nodes = cell_centers.len();
        let mut child_indptr = Vec::with_capacity(num_nodes + 1);
        let mut child_indices = Vec::new();
        child_indptr.push(0);
        for children in &children_lists {
            child_indices.extend_from_slice(children);
            child_indptr.push(child_indices.len());
        }

        let mut leaf_indptr = Vec::with_capacity(num_nodes + 1);
        let mut leaf_particles = Vec::with_capacity(n);
        leaf_indptr.push(0);
        for leaf in &node_leaves {
            leaf_particles.extend_from_slice(leaf);
            leaf_indptr.push(leaf_particles.len());
        }

        // Reuse primitive `graph_dfs_fn` to get exact bottom-up postorder traversal!
        let (_, postorder, _) = graph_dfs_fn(num_nodes, &child_indptr, &child_indices, 0)?;

        let mut com = vec![[0.0; 3]; num_nodes];
        let mut abs_weight = vec![0.0_f64; num_nodes];
        let mut monopole = vec![0.0_f64; num_nodes];
        let mut dipole = vec![[0.0; 3]; num_nodes];
        let mut quadrupole = vec![[0.0; 9]; num_nodes];

        for node in postorder {
            let c_start = child_indptr[node];
            let c_end = child_indptr[node + 1];

            if c_start == c_end {
                // Leaf node: compute moments directly from contained particles.
                let l_start = leaf_indptr[node];
                let l_end = leaf_indptr[node + 1];
                let mut aw = 0.0_f64;
                let mut weighted_pos = [0.0_f64; 3];
                for &pid in &leaf_particles[l_start..l_end] {
                    let w = charges[pid].abs();
                    aw += w;
                    weighted_pos[0] += w * positions[3 * pid];
                    weighted_pos[1] += w * positions[3 * pid + 1];
                    weighted_pos[2] += w * positions[3 * pid + 2];
                }
                let center = if aw > 0.0 {
                    [
                        weighted_pos[0] / aw,
                        weighted_pos[1] / aw,
                        weighted_pos[2] / aw,
                    ]
                } else {
                    cell_centers[node]
                };
                abs_weight[node] = aw;
                com[node] = center;

                let mut m_val = 0.0_f64;
                let mut p_vec = [0.0_f64; 3];
                let mut q_mat = [0.0_f64; 9];
                for &pid in &leaf_particles[l_start..l_end] {
                    let q = charges[pid];
                    let dx = positions[3 * pid] - center[0];
                    let dy = positions[3 * pid + 1] - center[1];
                    let dz = positions[3 * pid + 2] - center[2];
                    let d2 = dx * dx + dy * dy + dz * dz;
                    m_val += q;
                    p_vec[0] += q * dx;
                    p_vec[1] += q * dy;
                    p_vec[2] += q * dz;

                    let d_arr = [dx, dy, dz];
                    for a in 0..3 {
                        for b in 0..3 {
                            let delta_ab = if a == b { d2 } else { 0.0 };
                            q_mat[3 * a + b] += q * (3.0 * d_arr[a] * d_arr[b] - delta_ab);
                        }
                    }
                }
                monopole[node] = m_val;
                dipole[node] = p_vec;
                quadrupole[node] = q_mat;
            } else {
                // Internal node: aggregate children via exact parallel-axis shift theorem.
                let mut aw = 0.0_f64;
                let mut weighted_pos = [0.0_f64; 3];
                for &child in &child_indices[c_start..c_end] {
                    let cw = abs_weight[child];
                    aw += cw;
                    weighted_pos[0] += cw * com[child][0];
                    weighted_pos[1] += cw * com[child][1];
                    weighted_pos[2] += cw * com[child][2];
                }
                let center = if aw > 0.0 {
                    [
                        weighted_pos[0] / aw,
                        weighted_pos[1] / aw,
                        weighted_pos[2] / aw,
                    ]
                } else {
                    cell_centers[node]
                };
                abs_weight[node] = aw;
                com[node] = center;

                let mut m_val = 0.0_f64;
                let mut p_vec = [0.0_f64; 3];
                let mut q_mat = [0.0_f64; 9];
                for &child in &child_indices[c_start..c_end] {
                    let mc = monopole[child];
                    let pc = dipole[child];
                    let qc = quadrupole[child];
                    let a_vec = [
                        com[child][0] - center[0],
                        com[child][1] - center[1],
                        com[child][2] - center[2],
                    ];
                    let a2 = a_vec[0] * a_vec[0] + a_vec[1] * a_vec[1] + a_vec[2] * a_vec[2];
                    let pc_dot_a = pc[0] * a_vec[0] + pc[1] * a_vec[1] + pc[2] * a_vec[2];

                    m_val += mc;
                    p_vec[0] += pc[0] + mc * a_vec[0];
                    p_vec[1] += pc[1] + mc * a_vec[1];
                    p_vec[2] += pc[2] + mc * a_vec[2];

                    for row in 0..3 {
                        for col in 0..3 {
                            let diag_a2 = if row == col { a2 } else { 0.0 };
                            let diag_pa = if row == col { pc_dot_a } else { 0.0 };
                            q_mat[3 * row + col] += qc[3 * row + col]
                                + 3.0 * (pc[row] * a_vec[col] + a_vec[row] * pc[col])
                                - 2.0 * diag_pa
                                + mc * (3.0 * a_vec[row] * a_vec[col] - diag_a2);
                        }
                    }
                }
                monopole[node] = m_val;
                dipole[node] = p_vec;
                quadrupole[node] = q_mat;
            }
        }

        Ok(Self {
            num_nodes,
            child_indptr,
            child_indices,
            cell_centers,
            half_widths,
            leaf_indptr,
            leaf_particles,
            com,
            abs_weight,
            monopole,
            dipole,
            quadrupole,
        })
    }
}

// ===========================================================================
// LAYER 4: Particle-Based Interaction and Trajectory Methods
// ===========================================================================

/// Direct O(N^2) pairwise inverse-square force and potential evaluation (parallel).
///
/// Computes `F_i = coupling * q_i * sum_{j != i} q_j (r_i - r_j) / (|r_i - r_j|^2 + eps^2)^(3/2)`
/// and `phi_i = coupling * sum_{j != i} q_j / sqrt(|r_i - r_j|^2 + eps^2)`.
pub fn direct_nbody_parallel(
    positions: &[f64],
    charges: &[f64],
    n: usize,
    coupling: f64,
    softening: f64,
    num_threads: usize,
    forces_out: &mut [f64],
    potentials_out: &mut [f64],
) -> Result<(), c_int> {
    if n == 0
        || positions.len() < n * 3
        || charges.len() < n
        || forces_out.len() < n * 3
        || potentials_out.len() < n
        || !coupling.is_finite()
        || !softening.is_finite()
        || softening < 0.0
    {
        return Err(STATUS_INVALID_ARG);
    }

    let eps2 = softening * softening;
    let threads = resolve_thread_count(num_threads, n);

    let compute_chunk = |start: usize, f_chunk: &mut [f64], p_chunk: &mut [f64]| {
        let count = p_chunk.len();
        for local_i in 0..count {
            let i = start + local_i;
            let xi = positions[3 * i];
            let yi = positions[3 * i + 1];
            let zi = positions[3 * i + 2];
            let qi = charges[i];
            let mut ex = 0.0_f64;
            let mut ey = 0.0_f64;
            let mut ez = 0.0_f64;
            let mut phi = 0.0_f64;

            for j in 0..n {
                if j == i {
                    continue;
                }
                let rx = xi - positions[3 * j];
                let ry = yi - positions[3 * j + 1];
                let rz = zi - positions[3 * j + 2];
                let r2 = rx * rx + ry * ry + rz * rz + eps2;
                if r2 == 0.0 {
                    continue;
                }
                let inv_r = 1.0 / r2.sqrt();
                let inv_r3 = inv_r / r2;
                let qj = charges[j];
                phi += qj * inv_r;
                let fac = qj * inv_r3;
                ex += fac * rx;
                ey += fac * ry;
                ez += fac * rz;
            }
            p_chunk[local_i] = coupling * phi;
            let scale = coupling * qi;
            f_chunk[3 * local_i] = scale * ex;
            f_chunk[3 * local_i + 1] = scale * ey;
            f_chunk[3 * local_i + 2] = scale * ez;
        }
    };

    if threads == 1 {
        compute_chunk(0, &mut forces_out[..n * 3], &mut potentials_out[..n]);
    } else {
        let chunk_n = n.div_ceil(threads);
        thread::scope(|scope| {
            let mut f_rest = &mut forces_out[..n * 3];
            let mut p_rest = &mut potentials_out[..n];
            let mut start = 0usize;
            while !p_rest.is_empty() {
                let take = chunk_n.min(p_rest.len());
                let (f_chunk, f_next) = f_rest.split_at_mut(take * 3);
                let (p_chunk, p_next) = p_rest.split_at_mut(take);
                f_rest = f_next;
                p_rest = p_next;
                let chunk_start = start;
                start += take;
                scope.spawn(move || compute_chunk(chunk_start, f_chunk, p_chunk));
            }
        });
    }
    Ok(())
}

/// Barnes-Hut O(N log N) octree force and potential evaluation (parallel).
///
/// Reuses `Octree::build` (affine transform + `graph_dfs_fn` postorder multipoles)
/// and performs pruned iterative DFS on the CSR octree graph per particle.
/// Supports `multipole_order` in `{0 (monopole), 1 (+dipole), 2 (+quadrupole)}`.
#[allow(clippy::too_many_arguments)]
pub fn barnes_hut_parallel(
    positions: &[f64],
    charges: &[f64],
    n: usize,
    coupling: f64,
    theta: f64,
    softening: f64,
    multipole_order: c_int,
    max_leaf_size: usize,
    num_threads: usize,
    forces_out: &mut [f64],
    potentials_out: &mut [f64],
) -> Result<(), c_int> {
    if n == 0
        || positions.len() < n * 3
        || charges.len() < n
        || forces_out.len() < n * 3
        || potentials_out.len() < n
        || !coupling.is_finite()
        || !theta.is_finite()
        || theta < 0.0
        || !softening.is_finite()
        || softening < 0.0
        || !(0..=2).contains(&multipole_order)
        || max_leaf_size == 0
    {
        return Err(STATUS_INVALID_ARG);
    }

    let tree = Octree::build(positions, charges, n, max_leaf_size, num_threads)?;
    let eps2 = softening * softening;
    let threads = resolve_thread_count(num_threads, n);

    let eval_chunk = |start: usize, f_chunk: &mut [f64], p_chunk: &mut [f64]| {
        let tree_ref = &tree;
        let count = p_chunk.len();
        let mut stack: Vec<usize> = Vec::with_capacity(64);

        for local_i in 0..count {
            let i = start + local_i;
            let xi = positions[3 * i];
            let yi = positions[3 * i + 1];
            let zi = positions[3 * i + 2];
            let qi = charges[i];
            let mut ex = 0.0_f64;
            let mut ey = 0.0_f64;
            let mut ez = 0.0_f64;
            let mut phi = 0.0_f64;

            stack.clear();
            stack.push(0);

            while let Some(node) = stack.pop() {
                let c_start = tree_ref.child_indptr[node];
                let c_end = tree_ref.child_indptr[node + 1];

                if c_start == c_end {
                    // Leaf node: exact direct sum over leaf particles (skipping self).
                    let l_start = tree_ref.leaf_indptr[node];
                    let l_end = tree_ref.leaf_indptr[node + 1];
                    for &j in &tree_ref.leaf_particles[l_start..l_end] {
                        if j == i {
                            continue;
                        }
                        let rx = xi - positions[3 * j];
                        let ry = yi - positions[3 * j + 1];
                        let rz = zi - positions[3 * j + 2];
                        let r2 = rx * rx + ry * ry + rz * rz + eps2;
                        if r2 == 0.0 {
                            continue;
                        }
                        let inv_r = 1.0 / r2.sqrt();
                        let inv_r3 = inv_r / r2;
                        let qj = charges[j];
                        phi += qj * inv_r;
                        let fac = qj * inv_r3;
                        ex += fac * rx;
                        ey += fac * ry;
                        ez += fac * rz;
                    }
                    continue;
                }

                // Internal node: check Barnes-Hut opening criterion s / d < theta.
                let cc = tree_ref.cell_centers[node];
                let hw = tree_ref.half_widths[node];
                let inside_cell = (xi - cc[0]).abs() <= hw
                    && (yi - cc[1]).abs() <= hw
                    && (zi - cc[2]).abs() <= hw;

                let com = tree_ref.com[node];
                let rx = xi - com[0];
                let ry = yi - com[1];
                let rz = zi - com[2];
                let dist_sq = rx * rx + ry * ry + rz * rz;
                let dist = dist_sq.sqrt();
                let cell_size = 2.0 * hw;

                if !inside_cell && dist > 0.0 && cell_size < theta * dist {
                    let r2 = dist_sq + eps2;
                    let inv_r = 1.0 / r2.sqrt();
                    let inv_r2 = 1.0 / r2;
                    let inv_r3 = inv_r * inv_r2;

                    // Order 0: monopole
                    let m = tree_ref.monopole[node];
                    phi += m * inv_r;
                    let m_fac = m * inv_r3;
                    ex += m_fac * rx;
                    ey += m_fac * ry;
                    ez += m_fac * rz;

                    // Order >= 1: dipole
                    if multipole_order >= 1 {
                        let p = tree_ref.dipole[node];
                        let p_dot_r = p[0] * rx + p[1] * ry + p[2] * rz;
                        let inv_r5 = inv_r3 * inv_r2;
                        phi += p_dot_r * inv_r3;
                        let dip_fac = 3.0 * p_dot_r * inv_r5;
                        ex += dip_fac * rx - p[0] * inv_r3;
                        ey += dip_fac * ry - p[1] * inv_r3;
                        ez += dip_fac * rz - p[2] * inv_r3;

                        // Order >= 2: traceless quadrupole
                        if multipole_order >= 2 {
                            let q = tree_ref.quadrupole[node];
                            let qrx = q[0] * rx + q[1] * ry + q[2] * rz;
                            let qry = q[3] * rx + q[4] * ry + q[5] * rz;
                            let qrz = q[6] * rx + q[7] * ry + q[8] * rz;
                            let r_q_r = rx * qrx + ry * qry + rz * qrz;
                            let inv_r7 = inv_r5 * inv_r2;
                            phi += 0.5 * r_q_r * inv_r5;
                            let quad_fac = 2.5 * r_q_r * inv_r7;
                            ex += quad_fac * rx - qrx * inv_r5;
                            ey += quad_fac * ry - qry * inv_r5;
                            ez += quad_fac * rz - qrz * inv_r5;
                        }
                    }
                } else {
                    for &child in &tree_ref.child_indices[c_start..c_end] {
                        stack.push(child);
                    }
                }
            }

            p_chunk[local_i] = coupling * phi;
            let scale = coupling * qi;
            f_chunk[3 * local_i] = scale * ex;
            f_chunk[3 * local_i + 1] = scale * ey;
            f_chunk[3 * local_i + 2] = scale * ez;
        }
    };

    if threads == 1 {
        eval_chunk(0, &mut forces_out[..n * 3], &mut potentials_out[..n]);
    } else {
        let chunk_n = n.div_ceil(threads);
        thread::scope(|scope| {
            let mut f_rest = &mut forces_out[..n * 3];
            let mut p_rest = &mut potentials_out[..n];
            let mut start = 0usize;
            while !p_rest.is_empty() {
                let take = chunk_n.min(p_rest.len());
                let (f_chunk, f_next) = f_rest.split_at_mut(take * 3);
                let (p_chunk, p_next) = p_rest.split_at_mut(take);
                f_rest = f_next;
                p_rest = p_next;
                let chunk_start = start;
                start += take;
                scope.spawn(move || eval_chunk(chunk_start, f_chunk, p_chunk));
            }
        });
    }

    Ok(())
}

/// Short-range O(N) particle forces via cell-list radius neighbor graph (parallel).
///
/// Reuses `build_radius_graph_parallel` (which reuses `apply_affine_3d_parallel`).
/// Supports Yukawa (screened Coulomb), Lennard-Jones, and cutoff soft-Coulomb.
#[allow(clippy::too_many_arguments)]
pub fn short_range_forces_parallel(
    positions: &[f64],
    charges: &[f64],
    n: usize,
    cutoff: f64,
    potential_kind: c_int,
    param1: f64,
    param2: f64,
    softening: f64,
    box_lengths: Option<[f64; 3]>,
    num_threads: usize,
    forces_out: &mut [f64],
    potentials_out: &mut [f64],
) -> Result<(), c_int> {
    if n == 0
        || positions.len() < n * 3
        || charges.len() < n
        || forces_out.len() < n * 3
        || potentials_out.len() < n
        || !cutoff.is_finite()
        || cutoff <= 0.0
        || !param1.is_finite()
        || !param2.is_finite()
        || !softening.is_finite()
        || softening < 0.0
    {
        return Err(STATUS_INVALID_ARG);
    }
    match potential_kind {
        POTENTIAL_YUKAWA => {
            if param2 <= 0.0 {
                return Err(STATUS_INVALID_ARG);
            }
        }
        POTENTIAL_LENNARD_JONES => {
            if param2 <= 0.0 {
                return Err(STATUS_INVALID_ARG);
            }
        }
        POTENTIAL_SOFT_COULOMB => {}
        _ => return Err(STATUS_INVALID_ARG),
    }

    let graph = build_radius_graph_parallel(positions, n, cutoff, box_lengths, num_threads)?;
    let eps2 = softening * softening;
    let bl = box_lengths.unwrap_or([0.0, 0.0, 0.0]);
    let threads = resolve_thread_count(num_threads, n);

    let eval_chunk = |start: usize, f_chunk: &mut [f64], u_chunk: &mut [f64]| {
        let g = &graph;
        let count = u_chunk.len();
        for local_i in 0..count {
            let i = start + local_i;
            let xi = positions[3 * i];
            let yi = positions[3 * i + 1];
            let zi = positions[3 * i + 2];
            let qi = charges[i];
            let mut fx = 0.0_f64;
            let mut fy = 0.0_f64;
            let mut fz = 0.0_f64;
            let mut u_half = 0.0_f64;

            for idx in g.indptr[i]..g.indptr[i + 1] {
                let j = g.indices[idx];
                let rx = wrap_displacement(xi - positions[3 * j], bl[0]);
                let ry = wrap_displacement(yi - positions[3 * j + 1], bl[1]);
                let rz = wrap_displacement(zi - positions[3 * j + 2], bl[2]);
                let r2 = rx * rx + ry * ry + rz * rz + eps2;
                if r2 == 0.0 {
                    continue;
                }
                let r = r2.sqrt();

                match potential_kind {
                    POTENTIAL_YUKAWA => {
                        let inv_lambda = 1.0 / param2;
                        let exp_term = (-r * inv_lambda).exp();
                        let qq_k = param1 * qi * charges[j];
                        let v_ij = qq_k * exp_term / r;
                        let f_over_r = qq_k * exp_term * (1.0 + r * inv_lambda) / (r2 * r);
                        u_half += 0.5 * v_ij;
                        fx += f_over_r * rx;
                        fy += f_over_r * ry;
                        fz += f_over_r * rz;
                    }
                    POTENTIAL_LENNARD_JONES => {
                        let eps_lj = param1;
                        let sig2 = param2 * param2;
                        let sr2 = sig2 / r2;
                        let sr6 = sr2 * sr2 * sr2;
                        let sr12 = sr6 * sr6;
                        let v_ij = 4.0 * eps_lj * (sr12 - sr6);
                        let f_over_r = 24.0 * eps_lj * (2.0 * sr12 - sr6) / r2;
                        u_half += 0.5 * v_ij;
                        fx += f_over_r * rx;
                        fy += f_over_r * ry;
                        fz += f_over_r * rz;
                    }
                    POTENTIAL_SOFT_COULOMB => {
                        let qq_k = param1 * qi * charges[j];
                        let v_ij = qq_k / r;
                        let f_over_r = qq_k / (r2 * r);
                        u_half += 0.5 * v_ij;
                        fx += f_over_r * rx;
                        fy += f_over_r * ry;
                        fz += f_over_r * rz;
                    }
                    _ => {}
                }
            }

            u_chunk[local_i] = u_half;
            f_chunk[3 * local_i] = fx;
            f_chunk[3 * local_i + 1] = fy;
            f_chunk[3 * local_i + 2] = fz;
        }
    };

    if threads == 1 {
        eval_chunk(0, &mut forces_out[..n * 3], &mut potentials_out[..n]);
    } else {
        let chunk_n = n.div_ceil(threads);
        thread::scope(|scope| {
            let mut f_rest = &mut forces_out[..n * 3];
            let mut u_rest = &mut potentials_out[..n];
            let mut start = 0usize;
            while !u_rest.is_empty() {
                let take = chunk_n.min(u_rest.len());
                let (f_chunk, f_next) = f_rest.split_at_mut(take * 3);
                let (u_chunk, u_next) = u_rest.split_at_mut(take);
                f_rest = f_next;
                u_rest = u_next;
                let chunk_start = start;
                start += take;
                scope.spawn(move || eval_chunk(chunk_start, f_chunk, u_chunk));
            }
        });
    }

    Ok(())
}

/// 3D Cloud-in-Cell (CIC) Particle-Mesh / Particle-in-Cell electrostatic solver.
///
/// Pipeline reusing internal primitives:
/// 1. `affine_matrix_3d` + `apply_affine_3d_parallel` maps world positions to grid coordinates.
/// 2. CIC trilinear charge deposition onto `(nx, ny, nz)` mesh.
/// 3. 7-point 3D discrete Poisson solve `-nabla^2 phi = 4 pi k rho` (Dirichlet `phi = 0` on
///    boundary) via `csr_solve_cg_parallel`.
/// 4. Central-difference electric field `E = -nabla phi` on the mesh.
/// 5. Parallel CIC trilinear interpolation back to particle forces `F_i = q_i E(r_i)` and `phi_i`.
#[allow(clippy::too_many_arguments)]
pub fn particle_mesh_parallel(
    positions: &[f64],
    charges: &[f64],
    n: usize,
    box_min: [f64; 3],
    box_max: [f64; 3],
    nx: usize,
    ny: usize,
    nz: usize,
    coupling: f64,
    cg_tol: f64,
    cg_max_iter: usize,
    num_threads: usize,
    forces_out: &mut [f64],
    potentials_out: &mut [f64],
) -> Result<usize, c_int> {
    if n == 0
        || nx < 3
        || ny < 3
        || nz < 3
        || positions.len() < n * 3
        || charges.len() < n
        || forces_out.len() < n * 3
        || potentials_out.len() < n
        || !coupling.is_finite()
        || !cg_tol.is_finite()
        || cg_tol <= 0.0
        || cg_max_iter == 0
    {
        return Err(STATUS_INVALID_ARG);
    }
    for d in 0..3 {
        if !box_min[d].is_finite() || !box_max[d].is_finite() || box_max[d] <= box_min[d] {
            return Err(STATUS_INVALID_ARG);
        }
    }

    let hx = (box_max[0] - box_min[0]) / ((nx - 1) as f64);
    let hy = (box_max[1] - box_min[1]) / ((ny - 1) as f64);
    let hz = (box_max[2] - box_min[2]) / ((nz - 1) as f64);
    let inv_hx = 1.0 / hx;
    let inv_hy = 1.0 / hy;
    let inv_hz = 1.0 / hz;
    let cell_vol = hx * hy * hz;

    // 1. Map particle positions into grid coordinates [0, N_d - 1] via affine transform.
    let world_to_grid = affine_matrix_3d(
        [inv_hx, inv_hy, inv_hz],
        [0.0, 0.0, 1.0],
        0.0,
        [-box_min[0] * inv_hx, -box_min[1] * inv_hy, -box_min[2] * inv_hz],
    )?;
    let mut grid_pos = vec![0.0_f64; n * 3];
    apply_affine_3d_parallel(&world_to_grid, positions, n, num_threads, &mut grid_pos)?;

    // 2. CIC trilinear charge deposition -> charge density rho on full (nx, ny, nz) grid.
    let grid_idx = |ix: usize, iy: usize, iz: usize| -> usize { (ix * ny + iy) * nz + iz };
    let total_grid = nx * ny * nz;
    let mut rho = vec![0.0_f64; total_grid];
    let max_gx = (nx - 1) as f64 - 1e-12;
    let max_gy = (ny - 1) as f64 - 1e-12;
    let max_gz = (nz - 1) as f64 - 1e-12;

    for i in 0..n {
        let gx = grid_pos[3 * i].clamp(0.0, max_gx);
        let gy = grid_pos[3 * i + 1].clamp(0.0, max_gy);
        let gz = grid_pos[3 * i + 2].clamp(0.0, max_gz);
        let ix = (gx.floor() as usize).min(nx - 2);
        let iy = (gy.floor() as usize).min(ny - 2);
        let iz = (gz.floor() as usize).min(nz - 2);
        let fx = gx - ix as f64;
        let fy = gy - iy as f64;
        let fz = gz - iz as f64;
        let q_density = charges[i] / cell_vol;

        let wx = [1.0 - fx, fx];
        let wy = [1.0 - fy, fy];
        let wz = [1.0 - fz, fz];
        for ox in 0..2 {
            for oy in 0..2 {
                let wxy = q_density * wx[ox] * wy[oy];
                for oz in 0..2 {
                    rho[grid_idx(ix + ox, iy + oy, iz + oz)] += wxy * wz[oz];
                }
            }
        }
    }

    // 3. Assemble 7-point 3D SPD negative Laplacian on interior nodes & solve via CG.
    let inx = nx - 2;
    let iny = ny - 2;
    let inz = nz - 2;
    let n_int = inx * iny * inz;
    let inv_hx2 = inv_hx * inv_hx;
    let inv_hy2 = inv_hy * inv_hy;
    let inv_hz2 = inv_hz * inv_hz;
    let diag_val = 2.0 * (inv_hx2 + inv_hy2 + inv_hz2);
    let rhs_scale = 4.0 * PI * coupling;

    let int_idx = |i: usize, j: usize, k: usize| -> usize { (i * iny + j) * inz + k };

    let mut indptr = Vec::with_capacity(n_int + 1);
    let mut indices = Vec::with_capacity(n_int * 7);
    let mut data = Vec::with_capacity(n_int * 7);
    let mut rhs = vec![0.0_f64; n_int];
    indptr.push(0);

    for i in 0..inx {
        for j in 0..iny {
            for k in 0..inz {
                let row = int_idx(i, j, k);
                rhs[row] = rhs_scale * rho[grid_idx(i + 1, j + 1, k + 1)];

                if i > 0 {
                    indices.push(int_idx(i - 1, j, k));
                    data.push(-inv_hx2);
                }
                if j > 0 {
                    indices.push(int_idx(i, j - 1, k));
                    data.push(-inv_hy2);
                }
                if k > 0 {
                    indices.push(int_idx(i, j, k - 1));
                    data.push(-inv_hz2);
                }
                indices.push(row);
                data.push(diag_val);
                if k + 1 < inz {
                    indices.push(int_idx(i, j, k + 1));
                    data.push(-inv_hz2);
                }
                if j + 1 < iny {
                    indices.push(int_idx(i, j + 1, k));
                    data.push(-inv_hy2);
                }
                if i + 1 < inx {
                    indices.push(int_idx(i + 1, j, k));
                    data.push(-inv_hx2);
                }
                indptr.push(indices.len());
            }
        }
    }

    let laplacian = CsrMatrix {
        nrows: n_int,
        ncols: n_int,
        indptr,
        indices,
        data,
    };
    let mut phi_int = vec![0.0_f64; n_int];
    let cg_iters = csr_solve_cg_parallel(
        laplacian.as_view(),
        &rhs,
        &mut phi_int,
        cg_tol,
        cg_max_iter,
        num_threads,
    )?;

    let mut phi_grid = vec![0.0_f64; total_grid];
    for i in 0..inx {
        for j in 0..iny {
            for k in 0..inz {
                phi_grid[grid_idx(i + 1, j + 1, k + 1)] = phi_int[int_idx(i, j, k)];
            }
        }
    }

    // 4. Compute grid electric field E = -nabla phi via central (interior) / one-sided (boundary) FD.
    let mut ex_grid = vec![0.0_f64; total_grid];
    let mut ey_grid = vec![0.0_f64; total_grid];
    let mut ez_grid = vec![0.0_f64; total_grid];

    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                let idx = grid_idx(ix, iy, iz);
                ex_grid[idx] = if ix == 0 {
                    -(phi_grid[grid_idx(1, iy, iz)] - phi_grid[idx]) * inv_hx
                } else if ix == nx - 1 {
                    -(phi_grid[idx] - phi_grid[grid_idx(nx - 2, iy, iz)]) * inv_hx
                } else {
                    -0.5 * (phi_grid[grid_idx(ix + 1, iy, iz)] - phi_grid[grid_idx(ix - 1, iy, iz)])
                        * inv_hx
                };
                ey_grid[idx] = if iy == 0 {
                    -(phi_grid[grid_idx(ix, 1, iz)] - phi_grid[idx]) * inv_hy
                } else if iy == ny - 1 {
                    -(phi_grid[idx] - phi_grid[grid_idx(ix, ny - 2, iz)]) * inv_hy
                } else {
                    -0.5 * (phi_grid[grid_idx(ix, iy + 1, iz)] - phi_grid[grid_idx(ix, iy - 1, iz)])
                        * inv_hy
                };
                ez_grid[idx] = if iz == 0 {
                    -(phi_grid[grid_idx(ix, iy, 1)] - phi_grid[idx]) * inv_hz
                } else if iz == nz - 1 {
                    -(phi_grid[idx] - phi_grid[grid_idx(ix, iy, nz - 2)]) * inv_hz
                } else {
                    -0.5 * (phi_grid[grid_idx(ix, iy, iz + 1)] - phi_grid[grid_idx(ix, iy, iz - 1)])
                        * inv_hz
                };
            }
        }
    }

    // 5. CIC trilinear interpolation back to particle positions in parallel.
    let threads = resolve_thread_count(num_threads, n);
    let gather_chunk = |start: usize, f_chunk: &mut [f64], p_chunk: &mut [f64]| {
        let count = p_chunk.len();
        for local_i in 0..count {
            let i = start + local_i;
            let gx = grid_pos[3 * i].clamp(0.0, max_gx);
            let gy = grid_pos[3 * i + 1].clamp(0.0, max_gy);
            let gz = grid_pos[3 * i + 2].clamp(0.0, max_gz);
            let ix = (gx.floor() as usize).min(nx - 2);
            let iy = (gy.floor() as usize).min(ny - 2);
            let iz = (gz.floor() as usize).min(nz - 2);
            let fx = gx - ix as f64;
            let fy = gy - iy as f64;
            let fz = gz - iz as f64;

            let wx = [1.0 - fx, fx];
            let wy = [1.0 - fy, fy];
            let wz = [1.0 - fz, fz];

            let mut ex = 0.0_f64;
            let mut ey = 0.0_f64;
            let mut ez = 0.0_f64;
            let mut phi = 0.0_f64;
            for ox in 0..2 {
                for oy in 0..2 {
                    let wxy = wx[ox] * wy[oy];
                    for oz in 0..2 {
                        let w = wxy * wz[oz];
                        let g_id = grid_idx(ix + ox, iy + oy, iz + oz);
                        ex += w * ex_grid[g_id];
                        ey += w * ey_grid[g_id];
                        ez += w * ez_grid[g_id];
                        phi += w * phi_grid[g_id];
                    }
                }
            }
            let qi = charges[i];
            p_chunk[local_i] = phi;
            f_chunk[3 * local_i] = qi * ex;
            f_chunk[3 * local_i + 1] = qi * ey;
            f_chunk[3 * local_i + 2] = qi * ez;
        }
    };

    if threads == 1 {
        gather_chunk(0, &mut forces_out[..n * 3], &mut potentials_out[..n]);
    } else {
        let chunk_n = n.div_ceil(threads);
        thread::scope(|scope| {
            let mut f_rest = &mut forces_out[..n * 3];
            let mut p_rest = &mut potentials_out[..n];
            let mut start = 0usize;
            while !p_rest.is_empty() {
                let take = chunk_n.min(p_rest.len());
                let (f_chunk, f_next) = f_rest.split_at_mut(take * 3);
                let (p_chunk, p_next) = p_rest.split_at_mut(take);
                f_rest = f_next;
                p_rest = p_next;
                let chunk_start = start;
                start += take;
                scope.spawn(move || gather_chunk(chunk_start, f_chunk, p_chunk));
            }
        });
    }

    Ok(cg_iters)
}

/// Boris electromagnetic Lorentz particle pusher `m dv/dt = q (E + v x B)` (parallel).
///
/// Reuses `rotation_matrix_3d` (Rodrigues SO(3)) with exact Boris angle
/// `theta = -2 * atan(q * |B| * dt / (2 m))` so magnetic rotation conserves kinetic energy.
#[allow(clippy::too_many_arguments)]
pub fn boris_push_parallel(
    positions: &[f64],
    velocities: &[f64],
    charges: &[f64],
    masses: &[f64],
    e_field: &[f64],
    b_field: &[f64],
    n: usize,
    dt: f64,
    num_threads: usize,
    pos_out: &mut [f64],
    vel_out: &mut [f64],
) -> Result<(), c_int> {
    if n == 0
        || !dt.is_finite()
        || positions.len() < n * 3
        || velocities.len() < n * 3
        || charges.len() < n
        || masses.len() < n
        || e_field.len() < n * 3
        || b_field.len() < n * 3
        || pos_out.len() < n * 3
        || vel_out.len() < n * 3
    {
        return Err(STATUS_INVALID_ARG);
    }
    if masses[..n].iter().any(|&m| !m.is_finite() || m <= 0.0) {
        return Err(STATUS_INVALID_ARG);
    }

    let threads = resolve_thread_count(num_threads, n);

    let push_chunk = |start: usize, p_chunk: &mut [f64], v_chunk: &mut [f64]| {
        let count = p_chunk.len() / 3;
        for local_i in 0..count {
            let i = start + local_i;
            let q_over_m_half_dt = 0.5 * dt * charges[i] / masses[i];

            let ex = e_field[3 * i];
            let ey = e_field[3 * i + 1];
            let ez = e_field[3 * i + 2];

            // 1. First half electric kick: v^- = v + (q dt / 2m) E
            let vmx = velocities[3 * i] + q_over_m_half_dt * ex;
            let vmy = velocities[3 * i + 1] + q_over_m_half_dt * ey;
            let vmz = velocities[3 * i + 2] + q_over_m_half_dt * ez;

            // 2. Magnetic rotation via Rodrigues `rotation_matrix_3d`
            let bx = b_field[3 * i];
            let by = b_field[3 * i + 1];
            let bz = b_field[3 * i + 2];
            let b_mag = (bx * bx + by * by + bz * bz).sqrt();

            let (vpx, vpy, vpz) = if b_mag > 0.0 && q_over_m_half_dt != 0.0 {
                let angle = -2.0 * (q_over_m_half_dt * b_mag).atan();
                // b_mag > 0 and finite angle guarantees Ok
                let rot = rotation_matrix_3d([bx, by, bz], angle)
                    .unwrap_or([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
                (
                    rot[0] * vmx + rot[1] * vmy + rot[2] * vmz,
                    rot[3] * vmx + rot[4] * vmy + rot[5] * vmz,
                    rot[6] * vmx + rot[7] * vmy + rot[8] * vmz,
                )
            } else {
                (vmx, vmy, vmz)
            };

            // 3. Second half electric kick & position drift
            let vx_new = vpx + q_over_m_half_dt * ex;
            let vy_new = vpy + q_over_m_half_dt * ey;
            let vz_new = vpz + q_over_m_half_dt * ez;

            v_chunk[3 * local_i] = vx_new;
            v_chunk[3 * local_i + 1] = vy_new;
            v_chunk[3 * local_i + 2] = vz_new;

            p_chunk[3 * local_i] = positions[3 * i] + dt * vx_new;
            p_chunk[3 * local_i + 1] = positions[3 * i + 1] + dt * vy_new;
            p_chunk[3 * local_i + 2] = positions[3 * i + 2] + dt * vz_new;
        }
    };

    if threads == 1 {
        push_chunk(0, &mut pos_out[..n * 3], &mut vel_out[..n * 3]);
    } else {
        let chunk_n = n.div_ceil(threads);
        thread::scope(|scope| {
            let mut p_rest = &mut pos_out[..n * 3];
            let mut v_rest = &mut vel_out[..n * 3];
            let mut start = 0usize;
            while !p_rest.is_empty() {
                let take = chunk_n.min(p_rest.len() / 3);
                let (p_chunk, p_next) = p_rest.split_at_mut(take * 3);
                let (v_chunk, v_next) = v_rest.split_at_mut(take * 3);
                p_rest = p_next;
                v_rest = v_next;
                let chunk_start = start;
                start += take;
                scope.spawn(move || push_chunk(chunk_start, p_chunk, v_chunk));
            }
        });
    }

    Ok(())
}

/// Velocity Verlet Stage 1 (half-kick + drift) in parallel across `n` particles.
#[allow(clippy::too_many_arguments)]
pub fn velocity_verlet_drift_parallel(
    positions: &[f64],
    velocities: &[f64],
    forces: &[f64],
    masses: &[f64],
    n: usize,
    dt: f64,
    num_threads: usize,
    pos_out: &mut [f64],
    half_vel_out: &mut [f64],
) -> Result<(), c_int> {
    if n == 0
        || !dt.is_finite()
        || positions.len() < n * 3
        || velocities.len() < n * 3
        || forces.len() < n * 3
        || masses.len() < n
        || pos_out.len() < n * 3
        || half_vel_out.len() < n * 3
    {
        return Err(STATUS_INVALID_ARG);
    }
    if masses[..n].iter().any(|&m| !m.is_finite() || m <= 0.0) {
        return Err(STATUS_INVALID_ARG);
    }

    let half_dt = 0.5 * dt;
    let threads = resolve_thread_count(num_threads, n);

    let step_chunk = |start: usize, p_chunk: &mut [f64], hv_chunk: &mut [f64]| {
        let count = p_chunk.len() / 3;
        for local_i in 0..count {
            let i = start + local_i;
            let inv_m = 1.0 / masses[i];
            for d in 0..3 {
                let hv = velocities[3 * i + d] + half_dt * forces[3 * i + d] * inv_m;
                hv_chunk[3 * local_i + d] = hv;
                p_chunk[3 * local_i + d] = positions[3 * i + d] + dt * hv;
            }
        }
    };

    if threads == 1 {
        step_chunk(0, &mut pos_out[..n * 3], &mut half_vel_out[..n * 3]);
    } else {
        let chunk_n = n.div_ceil(threads);
        thread::scope(|scope| {
            let mut p_rest = &mut pos_out[..n * 3];
            let mut hv_rest = &mut half_vel_out[..n * 3];
            let mut start = 0usize;
            while !p_rest.is_empty() {
                let take = chunk_n.min(p_rest.len() / 3);
                let (p_chunk, p_next) = p_rest.split_at_mut(take * 3);
                let (hv_chunk, hv_next) = hv_rest.split_at_mut(take * 3);
                p_rest = p_next;
                hv_rest = hv_next;
                let chunk_start = start;
                start += take;
                scope.spawn(move || step_chunk(chunk_start, p_chunk, hv_chunk));
            }
        });
    }

    Ok(())
}

/// Velocity Verlet Stage 2 (closing half-kick) in parallel across `n` particles.
pub fn velocity_verlet_kick_parallel(
    half_velocities: &[f64],
    forces_next: &[f64],
    masses: &[f64],
    n: usize,
    dt: f64,
    num_threads: usize,
    vel_out: &mut [f64],
) -> Result<(), c_int> {
    if n == 0
        || !dt.is_finite()
        || half_velocities.len() < n * 3
        || forces_next.len() < n * 3
        || masses.len() < n
        || vel_out.len() < n * 3
    {
        return Err(STATUS_INVALID_ARG);
    }
    if masses[..n].iter().any(|&m| !m.is_finite() || m <= 0.0) {
        return Err(STATUS_INVALID_ARG);
    }

    let half_dt = 0.5 * dt;
    let threads = resolve_thread_count(num_threads, n);

    let step_chunk = |start: usize, v_chunk: &mut [f64]| {
        let count = v_chunk.len() / 3;
        for local_i in 0..count {
            let i = start + local_i;
            let inv_m = 1.0 / masses[i];
            for d in 0..3 {
                v_chunk[3 * local_i + d] =
                    half_velocities[3 * i + d] + half_dt * forces_next[3 * i + d] * inv_m;
            }
        }
    };

    if threads == 1 {
        step_chunk(0, &mut vel_out[..n * 3]);
    } else {
        let chunk_n = n.div_ceil(threads);
        thread::scope(|scope| {
            for (chunk_idx, v_chunk) in vel_out[..n * 3].chunks_mut(chunk_n * 3).enumerate() {
                let chunk_start = chunk_idx * chunk_n;
                scope.spawn(move || step_chunk(chunk_start, v_chunk));
            }
        });
    }

    Ok(())
}

// ===========================================================================
// C-ABI EXPORTS FOR LAYERS 2, 3, AND 4
// ===========================================================================

#[no_mangle]
pub unsafe extern "C" fn iem_matmul_dense_f64(
    a: *const f64,
    b: *const f64,
    m: usize,
    k: usize,
    n: usize,
    num_threads: usize,
    c_out: *mut f64,
) -> c_int {
    if a.is_null() || b.is_null() || c_out.is_null() || m == 0 || k == 0 || n == 0 {
        return STATUS_INVALID_ARG;
    }
    match matmul_dense_f64(
        slice::from_raw_parts(a, m * k),
        slice::from_raw_parts(b, k * n),
        m,
        k,
        n,
        num_threads,
        slice::from_raw_parts_mut(c_out, m * n),
    ) {
        Ok(()) => STATUS_OK,
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_transpose_dense_f64(
    a: *const f64,
    nrows: usize,
    ncols: usize,
    out: *mut f64,
) -> c_int {
    if a.is_null() || out.is_null() || nrows == 0 || ncols == 0 {
        return STATUS_INVALID_ARG;
    }
    match transpose_dense_f64(
        slice::from_raw_parts(a, nrows * ncols),
        nrows,
        ncols,
        slice::from_raw_parts_mut(out, nrows * ncols),
    ) {
        Ok(()) => STATUS_OK,
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_rotation_matrix_3d(
    axis: *const f64,
    angle_rad: f64,
    rot_out: *mut f64,
) -> c_int {
    if axis.is_null() || rot_out.is_null() {
        return STATUS_INVALID_ARG;
    }
    let ax = slice::from_raw_parts(axis, 3);
    match rotation_matrix_3d([ax[0], ax[1], ax[2]], angle_rad) {
        Ok(rot) => {
            slice::from_raw_parts_mut(rot_out, 9).copy_from_slice(&rot);
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_affine_matrix_3d(
    scale: *const f64,
    axis: *const f64,
    angle_rad: f64,
    translation: *const f64,
    mat_out: *mut f64,
) -> c_int {
    if scale.is_null() || axis.is_null() || translation.is_null() || mat_out.is_null() {
        return STATUS_INVALID_ARG;
    }
    let sc = slice::from_raw_parts(scale, 3);
    let ax = slice::from_raw_parts(axis, 3);
    let tr = slice::from_raw_parts(translation, 3);
    match affine_matrix_3d(
        [sc[0], sc[1], sc[2]],
        [ax[0], ax[1], ax[2]],
        angle_rad,
        [tr[0], tr[1], tr[2]],
    ) {
        Ok(mat) => {
            slice::from_raw_parts_mut(mat_out, 16).copy_from_slice(&mat);
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_apply_affine_3d_parallel(
    transform_4x4: *const f64,
    points: *const f64,
    n_points: usize,
    num_threads: usize,
    out_points: *mut f64,
) -> c_int {
    if transform_4x4.is_null() || points.is_null() || out_points.is_null() || n_points == 0 {
        return STATUS_INVALID_ARG;
    }
    let t_slice = slice::from_raw_parts(transform_4x4, 16);
    let mut t_arr = [0.0_f64; 16];
    t_arr.copy_from_slice(t_slice);
    match apply_affine_3d_parallel(
        &t_arr,
        slice::from_raw_parts(points, n_points * 3),
        n_points,
        num_threads,
        slice::from_raw_parts_mut(out_points, n_points * 3),
    ) {
        Ok(()) => STATUS_OK,
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_pairwise_distances_parallel(
    x: *const f64,
    nx: usize,
    y: *const f64,
    ny: usize,
    dim: usize,
    box_lengths: *const f64,
    num_threads: usize,
    dist_out: *mut f64,
) -> c_int {
    if x.is_null() || y.is_null() || dist_out.is_null() || nx == 0 || ny == 0 || dim == 0 {
        return STATUS_INVALID_ARG;
    }
    let bl_opt = if box_lengths.is_null() {
        None
    } else {
        Some(slice::from_raw_parts(box_lengths, dim))
    };
    match pairwise_distances_parallel(
        slice::from_raw_parts(x, nx * dim),
        nx,
        slice::from_raw_parts(y, ny * dim),
        ny,
        dim,
        bl_opt,
        num_threads,
        slice::from_raw_parts_mut(dist_out, nx * ny),
    ) {
        Ok(()) => STATUS_OK,
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_graph_bfs(
    num_nodes: usize,
    indptr: *const usize,
    indices: *const usize,
    nnz: usize,
    source: usize,
    order_out: *mut usize,
    order_len_out: *mut usize,
    dist_out: *mut i64,
    parent_out: *mut i64,
) -> c_int {
    if indptr.is_null()
        || order_out.is_null()
        || order_len_out.is_null()
        || dist_out.is_null()
        || parent_out.is_null()
        || num_nodes == 0
        || (nnz > 0 && indices.is_null())
    {
        return STATUS_INVALID_ARG;
    }
    let idx_slice = if nnz == 0 {
        &[]
    } else {
        slice::from_raw_parts(indices, nnz)
    };
    match graph_bfs_fn(
        num_nodes,
        slice::from_raw_parts(indptr, num_nodes + 1),
        idx_slice,
        source,
    ) {
        Ok((order, dist, parent)) => {
            *order_len_out = order.len();
            slice::from_raw_parts_mut(order_out, order.len()).copy_from_slice(&order);
            slice::from_raw_parts_mut(dist_out, num_nodes).copy_from_slice(&dist);
            slice::from_raw_parts_mut(parent_out, num_nodes).copy_from_slice(&parent);
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_graph_dfs(
    num_nodes: usize,
    indptr: *const usize,
    indices: *const usize,
    nnz: usize,
    source: usize,
    preorder_out: *mut usize,
    postorder_out: *mut usize,
    visit_len_out: *mut usize,
    parent_out: *mut i64,
) -> c_int {
    if indptr.is_null()
        || preorder_out.is_null()
        || postorder_out.is_null()
        || visit_len_out.is_null()
        || parent_out.is_null()
        || num_nodes == 0
        || (nnz > 0 && indices.is_null())
    {
        return STATUS_INVALID_ARG;
    }
    let idx_slice = if nnz == 0 {
        &[]
    } else {
        slice::from_raw_parts(indices, nnz)
    };
    match graph_dfs_fn(
        num_nodes,
        slice::from_raw_parts(indptr, num_nodes + 1),
        idx_slice,
        source,
    ) {
        Ok((preorder, postorder, parent)) => {
            let len = preorder.len();
            *visit_len_out = len;
            slice::from_raw_parts_mut(preorder_out, len).copy_from_slice(&preorder);
            slice::from_raw_parts_mut(postorder_out, len).copy_from_slice(&postorder);
            slice::from_raw_parts_mut(parent_out, num_nodes).copy_from_slice(&parent);
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_graph_connected_components(
    num_nodes: usize,
    indptr: *const usize,
    indices: *const usize,
    nnz: usize,
    labels_out: *mut usize,
    num_components_out: *mut usize,
) -> c_int {
    if indptr.is_null()
        || labels_out.is_null()
        || num_components_out.is_null()
        || num_nodes == 0
        || (nnz > 0 && indices.is_null())
    {
        return STATUS_INVALID_ARG;
    }
    let idx_slice = if nnz == 0 {
        &[]
    } else {
        slice::from_raw_parts(indices, nnz)
    };
    match graph_connected_components_fn(
        num_nodes,
        slice::from_raw_parts(indptr, num_nodes + 1),
        idx_slice,
    ) {
        Ok((count, labels)) => {
            *num_components_out = count;
            slice::from_raw_parts_mut(labels_out, num_nodes).copy_from_slice(&labels);
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_graph_dijkstra(
    num_nodes: usize,
    indptr: *const usize,
    indices: *const usize,
    weights: *const f64,
    nnz: usize,
    source: usize,
    dist_out: *mut f64,
    parent_out: *mut i64,
) -> c_int {
    if indptr.is_null()
        || dist_out.is_null()
        || parent_out.is_null()
        || num_nodes == 0
        || (nnz > 0 && (indices.is_null() || weights.is_null()))
    {
        return STATUS_INVALID_ARG;
    }
    let idx_slice = if nnz == 0 {
        &[]
    } else {
        slice::from_raw_parts(indices, nnz)
    };
    let w_slice = if nnz == 0 {
        &[]
    } else {
        slice::from_raw_parts(weights, nnz)
    };
    match graph_dijkstra_fn(
        num_nodes,
        slice::from_raw_parts(indptr, num_nodes + 1),
        idx_slice,
        w_slice,
        source,
    ) {
        Ok((dist, parent)) => {
            slice::from_raw_parts_mut(dist_out, num_nodes).copy_from_slice(&dist);
            slice::from_raw_parts_mut(parent_out, num_nodes).copy_from_slice(&parent);
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_build_radius_graph_parallel(
    positions: *const f64,
    n_particles: usize,
    cutoff: f64,
    box_lengths: *const f64,
    num_threads: usize,
    out_graph: *mut CsrMatrixOut,
) -> c_int {
    if positions.is_null() || out_graph.is_null() || n_particles == 0 {
        return STATUS_INVALID_ARG;
    }
    let bl_opt = if box_lengths.is_null() {
        None
    } else {
        let s = slice::from_raw_parts(box_lengths, 3);
        Some([s[0], s[1], s[2]])
    };
    match build_radius_graph_parallel(
        slice::from_raw_parts(positions, n_particles * 3),
        n_particles,
        cutoff,
        bl_opt,
        num_threads,
    ) {
        Ok(csr) => {
            csr_matrix_into_out(csr, &mut *out_graph);
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_build_octree_f64(
    positions: *const f64,
    charges: *const f64,
    n_particles: usize,
    max_leaf_size: usize,
    num_threads: usize,
    out: *mut OctreeOut,
) -> c_int {
    if positions.is_null() || charges.is_null() || out.is_null() || n_particles == 0 {
        return STATUS_INVALID_ARG;
    }
    let tree = match Octree::build(
        slice::from_raw_parts(positions, n_particles * 3),
        slice::from_raw_parts(charges, n_particles),
        n_particles,
        max_leaf_size,
        num_threads,
    ) {
        Ok(t) => t,
        Err(code) => return code,
    };

    let num_nodes = tree.num_nodes;
    let num_edges = tree.child_indices.len();
    let mut flat_centers = Vec::with_capacity(num_nodes * 3);
    let mut flat_com = Vec::with_capacity(num_nodes * 3);
    let mut flat_dipoles = Vec::with_capacity(num_nodes * 3);
    let mut flat_quads = Vec::with_capacity(num_nodes * 9);
    let mut leaf_counts = Vec::with_capacity(num_nodes);

    for i in 0..num_nodes {
        flat_centers.extend_from_slice(&tree.cell_centers[i]);
        flat_com.extend_from_slice(&tree.com[i]);
        flat_dipoles.extend_from_slice(&tree.dipole[i]);
        flat_quads.extend_from_slice(&tree.quadrupole[i]);
        leaf_counts.push(tree.leaf_indptr[i + 1] - tree.leaf_indptr[i]);
    }

    let target = &mut *out;
    target.num_nodes = num_nodes;
    target.num_edges = num_edges;
    target.child_indptr = Box::into_raw(tree.child_indptr.into_boxed_slice()) as *mut usize;
    target.child_indices = Box::into_raw(tree.child_indices.into_boxed_slice()) as *mut usize;
    target.cell_centers = Box::into_raw(flat_centers.into_boxed_slice()) as *mut f64;
    target.half_widths = Box::into_raw(tree.half_widths.into_boxed_slice()) as *mut f64;
    target.com = Box::into_raw(flat_com.into_boxed_slice()) as *mut f64;
    target.monopoles = Box::into_raw(tree.monopole.into_boxed_slice()) as *mut f64;
    target.dipoles = Box::into_raw(flat_dipoles.into_boxed_slice()) as *mut f64;
    target.quadrupoles = Box::into_raw(flat_quads.into_boxed_slice()) as *mut f64;
    target.leaf_counts = Box::into_raw(leaf_counts.into_boxed_slice()) as *mut usize;
    STATUS_OK
}

#[no_mangle]
pub unsafe extern "C" fn iem_free_octree_f64(out: *mut OctreeOut) {
    if out.is_null() {
        return;
    }
    let t = &mut *out;
    let m = t.num_nodes;
    let e = t.num_edges;
    if !t.child_indptr.is_null() {
        let _ = Box::from_raw(ptr::slice_from_raw_parts_mut(t.child_indptr, m + 1));
        t.child_indptr = ptr::null_mut();
    }
    if !t.child_indices.is_null() {
        let _ = Box::from_raw(ptr::slice_from_raw_parts_mut(t.child_indices, e));
        t.child_indices = ptr::null_mut();
    }
    if !t.cell_centers.is_null() {
        let _ = Box::from_raw(ptr::slice_from_raw_parts_mut(t.cell_centers, m * 3));
        t.cell_centers = ptr::null_mut();
    }
    if !t.half_widths.is_null() {
        let _ = Box::from_raw(ptr::slice_from_raw_parts_mut(t.half_widths, m));
        t.half_widths = ptr::null_mut();
    }
    if !t.com.is_null() {
        let _ = Box::from_raw(ptr::slice_from_raw_parts_mut(t.com, m * 3));
        t.com = ptr::null_mut();
    }
    if !t.monopoles.is_null() {
        let _ = Box::from_raw(ptr::slice_from_raw_parts_mut(t.monopoles, m));
        t.monopoles = ptr::null_mut();
    }
    if !t.dipoles.is_null() {
        let _ = Box::from_raw(ptr::slice_from_raw_parts_mut(t.dipoles, m * 3));
        t.dipoles = ptr::null_mut();
    }
    if !t.quadrupoles.is_null() {
        let _ = Box::from_raw(ptr::slice_from_raw_parts_mut(t.quadrupoles, m * 9));
        t.quadrupoles = ptr::null_mut();
    }
    if !t.leaf_counts.is_null() {
        let _ = Box::from_raw(ptr::slice_from_raw_parts_mut(t.leaf_counts, m));
        t.leaf_counts = ptr::null_mut();
    }
    t.num_nodes = 0;
    t.num_edges = 0;
}

#[no_mangle]
pub unsafe extern "C" fn iem_direct_nbody_parallel(
    positions: *const f64,
    charges: *const f64,
    n: usize,
    coupling: f64,
    softening: f64,
    num_threads: usize,
    forces_out: *mut f64,
    potentials_out: *mut f64,
) -> c_int {
    if positions.is_null()
        || charges.is_null()
        || forces_out.is_null()
        || potentials_out.is_null()
        || n == 0
    {
        return STATUS_INVALID_ARG;
    }
    match direct_nbody_parallel(
        slice::from_raw_parts(positions, n * 3),
        slice::from_raw_parts(charges, n),
        n,
        coupling,
        softening,
        num_threads,
        slice::from_raw_parts_mut(forces_out, n * 3),
        slice::from_raw_parts_mut(potentials_out, n),
    ) {
        Ok(()) => STATUS_OK,
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_barnes_hut_parallel(
    positions: *const f64,
    charges: *const f64,
    n: usize,
    coupling: f64,
    theta: f64,
    softening: f64,
    multipole_order: c_int,
    max_leaf_size: usize,
    num_threads: usize,
    forces_out: *mut f64,
    potentials_out: *mut f64,
) -> c_int {
    if positions.is_null()
        || charges.is_null()
        || forces_out.is_null()
        || potentials_out.is_null()
        || n == 0
    {
        return STATUS_INVALID_ARG;
    }
    match barnes_hut_parallel(
        slice::from_raw_parts(positions, n * 3),
        slice::from_raw_parts(charges, n),
        n,
        coupling,
        theta,
        softening,
        multipole_order,
        max_leaf_size,
        num_threads,
        slice::from_raw_parts_mut(forces_out, n * 3),
        slice::from_raw_parts_mut(potentials_out, n),
    ) {
        Ok(()) => STATUS_OK,
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_short_range_forces_parallel(
    positions: *const f64,
    charges: *const f64,
    n: usize,
    cutoff: f64,
    potential_kind: c_int,
    param1: f64,
    param2: f64,
    softening: f64,
    box_lengths: *const f64,
    num_threads: usize,
    forces_out: *mut f64,
    potentials_out: *mut f64,
) -> c_int {
    if positions.is_null()
        || charges.is_null()
        || forces_out.is_null()
        || potentials_out.is_null()
        || n == 0
    {
        return STATUS_INVALID_ARG;
    }
    let bl_opt = if box_lengths.is_null() {
        None
    } else {
        let s = slice::from_raw_parts(box_lengths, 3);
        Some([s[0], s[1], s[2]])
    };
    match short_range_forces_parallel(
        slice::from_raw_parts(positions, n * 3),
        slice::from_raw_parts(charges, n),
        n,
        cutoff,
        potential_kind,
        param1,
        param2,
        softening,
        bl_opt,
        num_threads,
        slice::from_raw_parts_mut(forces_out, n * 3),
        slice::from_raw_parts_mut(potentials_out, n),
    ) {
        Ok(()) => STATUS_OK,
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_particle_mesh_parallel(
    positions: *const f64,
    charges: *const f64,
    n: usize,
    box_min: *const f64,
    box_max: *const f64,
    nx: usize,
    ny: usize,
    nz: usize,
    coupling: f64,
    cg_tol: f64,
    cg_max_iter: usize,
    num_threads: usize,
    forces_out: *mut f64,
    potentials_out: *mut f64,
    cg_iters_out: *mut usize,
) -> c_int {
    if positions.is_null()
        || charges.is_null()
        || box_min.is_null()
        || box_max.is_null()
        || forces_out.is_null()
        || potentials_out.is_null()
        || n == 0
    {
        return STATUS_INVALID_ARG;
    }
    let bmin = slice::from_raw_parts(box_min, 3);
    let bmax = slice::from_raw_parts(box_max, 3);
    match particle_mesh_parallel(
        slice::from_raw_parts(positions, n * 3),
        slice::from_raw_parts(charges, n),
        n,
        [bmin[0], bmin[1], bmin[2]],
        [bmax[0], bmax[1], bmax[2]],
        nx,
        ny,
        nz,
        coupling,
        cg_tol,
        cg_max_iter,
        num_threads,
        slice::from_raw_parts_mut(forces_out, n * 3),
        slice::from_raw_parts_mut(potentials_out, n),
    ) {
        Ok(iters) => {
            if !cg_iters_out.is_null() {
                *cg_iters_out = iters;
            }
            STATUS_OK
        }
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_boris_push_parallel(
    positions: *const f64,
    velocities: *const f64,
    charges: *const f64,
    masses: *const f64,
    e_field: *const f64,
    b_field: *const f64,
    n: usize,
    dt: f64,
    num_threads: usize,
    pos_out: *mut f64,
    vel_out: *mut f64,
) -> c_int {
    if positions.is_null()
        || velocities.is_null()
        || charges.is_null()
        || masses.is_null()
        || e_field.is_null()
        || b_field.is_null()
        || pos_out.is_null()
        || vel_out.is_null()
        || n == 0
    {
        return STATUS_INVALID_ARG;
    }
    match boris_push_parallel(
        slice::from_raw_parts(positions, n * 3),
        slice::from_raw_parts(velocities, n * 3),
        slice::from_raw_parts(charges, n),
        slice::from_raw_parts(masses, n),
        slice::from_raw_parts(e_field, n * 3),
        slice::from_raw_parts(b_field, n * 3),
        n,
        dt,
        num_threads,
        slice::from_raw_parts_mut(pos_out, n * 3),
        slice::from_raw_parts_mut(vel_out, n * 3),
    ) {
        Ok(()) => STATUS_OK,
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_velocity_verlet_drift_parallel(
    positions: *const f64,
    velocities: *const f64,
    forces: *const f64,
    masses: *const f64,
    n: usize,
    dt: f64,
    num_threads: usize,
    pos_out: *mut f64,
    half_vel_out: *mut f64,
) -> c_int {
    if positions.is_null()
        || velocities.is_null()
        || forces.is_null()
        || masses.is_null()
        || pos_out.is_null()
        || half_vel_out.is_null()
        || n == 0
    {
        return STATUS_INVALID_ARG;
    }
    match velocity_verlet_drift_parallel(
        slice::from_raw_parts(positions, n * 3),
        slice::from_raw_parts(velocities, n * 3),
        slice::from_raw_parts(forces, n * 3),
        slice::from_raw_parts(masses, n),
        n,
        dt,
        num_threads,
        slice::from_raw_parts_mut(pos_out, n * 3),
        slice::from_raw_parts_mut(half_vel_out, n * 3),
    ) {
        Ok(()) => STATUS_OK,
        Err(code) => code,
    }
}

#[no_mangle]
pub unsafe extern "C" fn iem_velocity_verlet_kick_parallel(
    half_velocities: *const f64,
    forces_next: *const f64,
    masses: *const f64,
    n: usize,
    dt: f64,
    num_threads: usize,
    vel_out: *mut f64,
) -> c_int {
    if half_velocities.is_null()
        || forces_next.is_null()
        || masses.is_null()
        || vel_out.is_null()
        || n == 0
    {
        return STATUS_INVALID_ARG;
    }
    match velocity_verlet_kick_parallel(
        slice::from_raw_parts(half_velocities, n * 3),
        slice::from_raw_parts(forces_next, n * 3),
        slice::from_raw_parts(masses, n),
        n,
        dt,
        num_threads,
        slice::from_raw_parts_mut(vel_out, n * 3),
    ) {
        Ok(()) => STATUS_OK,
        Err(code) => code,
    }
}
