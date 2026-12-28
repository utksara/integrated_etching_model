//! Core and HPC/multicore numerical methods for the Integrated Etching Model (IEM).
//!
//! This Rust library implements every numerical method specified in
//! `iem/NUMERICAL_METHODS.md` plus multicore (`std::thread::scope`) HPC routines
//! for sparse linear algebra and batched ODE-PDE integration, and exposes a C-ABI
//! layer wrapped by `iem/numerical_methods.py`.
//!
//! External native dependency: system LAPACKE (`liblapacke`, linked via
//! `#[link(name = "lapacke")]`) for dense SVD, LU inversion, linear solves, and
//! eigenvalue decomposition.
//!
//! Build command:
//! ```bash
//! rustc --crate-type=cdylib -O iem/numerical_methods_hpc.rs \
//!     -o iem/libnumerical_methods_hpc.so
//! ```

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::convert::TryFrom;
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
