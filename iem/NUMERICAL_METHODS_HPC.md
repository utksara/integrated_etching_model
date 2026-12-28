# HPC & Multicore Numerical Methods (`iem/numerical_methods_hpc.rs`)

## Overview

[`numerical_methods_hpc.rs`](./numerical_methods_hpc.rs) is the self-contained Rust computational kernel for the Integrated Etching Model (IEM). It implements all core numerical routines documented in [`NUMERICAL_METHODS.md`](./NUMERICAL_METHODS.md) plus multicore HPC solvers using Rust's standard library (`std::thread::scope`) and direct FFI bindings to system LAPACKE (`liblapacke`), with zero external Cargo dependencies.

It compiles to a C-ABI shared library (`iem/libnumerical_methods_hpc.so`) loaded via `ctypes` by [`numerical_methods.py`](./numerical_methods.py).

## Build & Native Dependencies

- **Compiler**: `rustc` (tested with Rust 1.83, edition 2021).
- **System libraries**: `liblapacke` (`liblapack`, `libblas` / `libopenblas`).
- **Build command**:
  ```bash
  rustc --edition=2021 --crate-type=cdylib -O -D warnings \
      iem/numerical_methods_hpc.rs -o iem/libnumerical_methods_hpc.so
  ```

## Threading & Parallelism Strategy

- **Scoped threads (`std::thread::scope`)**: Zero heap-leaked thread handles and safe borrowing of immutable shared data (`CsrView`, `SparseLU`, `Octree`, particle arrays) with disjoint `&mut [f64]` output chunks.
- **`num_threads` convention**: `0` automatically uses `std::thread::available_parallelism()`. Workloads smaller than `PARALLEL_MIN_WORK = 64` (or `4096` output entries for dense matmul) execute single-threaded to avoid thread-launch overhead.
- **Python GIL safety**: Pure-Rust routines (sparse matvec, CG, BiCGSTAB, SparseLU multi-RHS, batched ODE-PDE, matrix transforms, radius graph, octree, Direct N-body, Barnes-Hut, short-range forces, Particle-Mesh, Boris, Velocity Verlet) run entirely in native Rust threads with zero Python callbacks.

---

## C-ABI Error Status Codes & Memory Ownership

Every `extern "C" fn iem_*` returns a `c_int` status code translated by `_check_status` in `numerical_methods.py`:

| Code | Constant | Python Exception |
|---|---|---|
| `0` | `STATUS_OK` | *(none)* |
| `1` | `STATUS_INVALID_ARG` | `ValueError` |
| `2` | `STATUS_SINGULAR` | `numpy.linalg.LinAlgError` |
| `3` | `STATUS_DEFECTIVE` | `numpy.linalg.LinAlgError` |
| `4` | `STATUS_NO_CONVERGENCE` | `RuntimeError` |
| `5` | `STATUS_LAPACK_ERROR` | `RuntimeError` |
| `6` | `STATUS_CALLBACK_ERROR` | Original Python callback exception |

Heap-allocated variable-size outputs (`CsrMatrixOut`, `OctreeOut`) are allocated as Rust `Box<[T]>` slices and must be released by calling `iem_free_csr_f64` or `iem_free_octree_f64` (handled automatically inside `try ... finally` blocks in `numerical_methods.py`).

---

## Multicore HPC Routines

### 1. Parallel CSR Sparse Matrix-Vector Product (`iem_csr_matvec_parallel`)
- **Equation**: $y_i = \sum_{k=\text{indptr}[i]}^{\text{indptr}[i+1]-1} \text{data}[k]\, x_{\text{indices}[k]}$.
- **Parallelism**: Partitions rows into disjoint chunks across worker threads.
- **Internal reuse**: Reused by CG, BiCGSTAB, and `solve_ode_pde_csr_fn`.

### 2. Parallel Jacobi-Preconditioned Conjugate Gradient (`iem_csr_solve_cg_parallel`)
- **Problem**: Symmetric positive-definite sparse linear system $A x = b$ (e.g. 3D Poisson equation).
- **Method**: Diagonal Jacobi preconditioner $M^{-1} = \operatorname{diag}(A)^{-1}$, stopping when $\|b - A x\|_2 \le \text{tol} \cdot \|b\|_2$, reusing `csr_matvec_parallel`.
- **Internal reuse**: Reused by `particle_mesh_parallel` to solve the 3D discrete 7-point Poisson system.

### 3. Parallel Jacobi-Preconditioned BiCGSTAB (`iem_csr_solve_bicgstab_parallel`)
- **Problem**: General non-symmetric sparse linear system $A x = b$ (e.g. advection-diffusion / drift-diffusion).
- **Method**: Right/Jacobi-preconditioned BiCGSTAB reusing `csr_matvec_parallel`.

### 4. Exact Partial-Pivoting `SparseLU` & Parallel Multi-RHS Solve (`iem_csr_lu_solve_multi_rhs_parallel`, `iem_invert_sparse_csr_f64`)
- **Factorization**: Left-looking column-oriented sparse LU with partial pivoting ($PA = LU$) using an indexed min-heap (`BinaryHeap<Reverse<usize>>`) for exact sparse reach in ascending pivot order and $O(\text{touched})$ workspace resets.
- **Parallelism**: Factorizes $A$ once; solves $A X = B$ for $k$ columns (or $A x_j = e_j$ for sparse inversion) concurrently across threads sharing `&SparseLU`.
- **Internal reuse**: Reused by `invert_sparse_csr_parallel`, `solve_dense_linear_system` (when `calculate_sparsity` classifies a Newton Jacobian of size $\ge 32$ as sparse), and `solve_ode_pde_csr_batch_parallel`.

### 5. Parallel Batched ODE-PDE Solver (`iem_solve_ode_pde_batch_csr_parallel`)
- **Problem**: Evolves $B$ independent initial states $y^{(b)}(t)$ under $\frac{dy}{dt} + L y = 0$ for sparse CSR $L$.
- **Optimization**: For `METHOD_IMPLICIT_EULER`, constructs $(I + \Delta t L)$ in CSR and factorizes it **once** with `SparseLU` (plus a second factorization only if the final clamped step differs from $\Delta t$), then runs all $B$ trajectories concurrently across threads sharing `&SparseLU`.

### 6. Parallel Finite-Difference Jacobian (`iem_fd_jacobian_parallel`)
- Estimates $J_{ij} = \frac{f_i(y + h_j e_j, t) - f_i(y, t)}{h_j}$ with $h_j = \varepsilon_{\text{FD}} \max(1, |y_j|)$, optionally fanning column perturbations across threads.

### 7. Parallel Matrix Transforms, Spatial Graphs & Particle Solvers
- **Matrix transforms**: Row-chunked `iem_matmul_dense_f64`, cache-tiled `iem_transpose_dense_f64`, parallel point transforms `iem_apply_affine_3d_parallel`, and row-chunked `iem_pairwise_distances_parallel`.
- **Spatial graphs & trees**:
  - `iem_build_radius_graph_parallel`: Affine cell-coordinate transform -> spatial hash table -> parallel 27-neighbor cell scan producing a CSR weighted graph.
  - `iem_build_octree_f64`: Affine unit-cube normalization -> depth-capped (32) octree subdivision into CSR child adjacency -> iterative `graph_dfs_fn` postorder bottom-up shift of monopole, dipole, and traceless quadrupole moments.
- **Particle solvers**:
  - `iem_direct_nbody_parallel`: Target-particle partitioned $O(N^2)$ pairwise force/potential kernel.
  - `iem_barnes_hut_parallel`: Builds `Octree` once, then shares `&Octree` read-only across threads for pruned iterative-DFS force evaluation ($O(N \log N)$).
  - `iem_short_range_forces_parallel`: Builds CSR radius neighbor graph once, then shares `&CsrMatrix` across threads for Yukawa, Lennard-Jones, and soft-Coulomb pair sums ($O(N)$).
  - `iem_particle_mesh_parallel`: Affine world-to-grid transform -> CIC deposition -> `csr_solve_cg_parallel` 3D Poisson solve -> central FD $\mathbf{E} = -\nabla \phi$ -> parallel CIC force/potential gather.
  - `iem_boris_push_parallel`, `iem_velocity_verlet_drift_parallel`, `iem_velocity_verlet_kick_parallel`: Particle-chunked parallel trajectory integrators (`boris_push_parallel` reuses `rotation_matrix_3d`).

---

## Exported C-ABI Symbol Index

- **Sparsity & LAPACKE Linear Algebra**: `iem_sparsity_dense_f64`, `iem_sparsity_dense_c64`, `iem_sparsity_csr_f64`, `iem_svd_f64`, `iem_svd_c64`, `iem_invert_dense_f64`, `iem_invert_dense_c64`, `iem_invert_sparse_csr_f64`, `iem_free_csr_f64`, `iem_diagonalize_f64`, `iem_diagonalize_c64`.
- **ODE & ODE-PDE**: `iem_explicit_euler_step`, `iem_midpoint_step`, `iem_rk4_step`, `iem_implicit_euler_step`, `iem_time_grid_len`, `iem_solve_ode`, `iem_solve_ode_pde_csr`, `iem_solve_ode_pde_batch_csr_parallel`, `iem_fd_jacobian_parallel`.
- **Sparse HPC**: `iem_csr_matvec_parallel`, `iem_csr_solve_cg_parallel`, `iem_csr_solve_bicgstab_parallel`, `iem_csr_lu_solve_multi_rhs_parallel`.
- **Matrix Transforms**: `iem_matmul_dense_f64`, `iem_transpose_dense_f64`, `iem_rotation_matrix_3d`, `iem_affine_matrix_3d`, `iem_apply_affine_3d_parallel`, `iem_pairwise_distances_parallel`.
- **Graph & Octree**: `iem_graph_bfs`, `iem_graph_dfs`, `iem_graph_connected_components`, `iem_graph_dijkstra`, `iem_build_radius_graph_parallel`, `iem_build_octree_f64`, `iem_free_octree_f64`.
- **Particle Methods**: `iem_direct_nbody_parallel`, `iem_barnes_hut_parallel`, `iem_short_range_forces_parallel`, `iem_particle_mesh_parallel`, `iem_boris_push_parallel`, `iem_velocity_verlet_drift_parallel`, `iem_velocity_verlet_kick_parallel`.
