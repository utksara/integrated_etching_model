# Numerical Methods (`iem/numerical_methods.py`)

## Architecture & Design Principles

- **Core in Rust, thin wrapper in Python**: All underlying numerical computation is implemented in Rust ([`numerical_methods_hpc.rs`](./numerical_methods_hpc.rs), compiled to `libnumerical_methods_hpc.so` linking system `liblapacke`). [`numerical_methods.py`](./numerical_methods.py) is a thin `ctypes` wrapper that marshals NumPy/SciPy arrays and translates Rust status codes into Python exceptions.
- **Layered internal reuse**: Higher-level algorithms compose lower-level primitives rather than re-implementing them:

```text
Layer 1: Core Linear Algebra & Differential Equations (LAPACKE, SparseLU, Multicore CG/BiCGSTAB, ODE/ODE-PDE)
    |
    v
Layer 2: Primitive Matrix Transformations (MatMul, Transpose, 3D Rodrigues Rotation, 4x4 Affine, Pairwise Distances)
    |
    v
Layer 3: Primitive Graph & Spatial Tree Algorithms (CSR BFS, DFS, Connected Components, Dijkstra, Cell-List Radius Graph, Octree)
    |
    v
Layer 4: Particle-Based Interactions & Pushers (Direct N-body, Barnes-Hut, Short-Range Cell-List, 3D CIC Particle-Mesh, Boris, Velocity Verlet)
```

- **Units (SI)**: Time $t, \Delta t$ in seconds $[\text{s}]$; lengths/positions $\mathbf{r}, r_c, \varepsilon, \lambda_D, \sigma$ in meters $[\text{m}]$; angles $\theta$ in radians $[\text{rad}]$; masses $m$ in $[\text{kg}]$; charges $q$ in $[\text{C}]$; velocities $\mathbf{v}$ in $[\text{m/s}]$; forces $\mathbf{F}$ in $[\text{N}]$; energies $U, \varepsilon_{\text{LJ}}$ in $[\text{J}]$; electric field $\mathbf{E}$ in $[\text{V/m}]$; magnetic field $\mathbf{B}$ in $[\text{T}]$; electrostatic potential $\phi$ in $[\text{V}]$ when coupling $k = \frac{1}{4\pi\varepsilon_0} \approx 8.98755 \times 10^9\ \text{N}\cdot\text{m}^2/\text{C}^2$.

---

## Pairwise Interactions with Other IEM Modules

`numerical_methods.py` is a foundational leaf component (imports no other IEM module) consumed by:
- **`gas_fd.py` / `plasma_fd.py`**: `solve_ode_pde`, `parallel_sparse_solve_bicgstab`, `parallel_sparse_lu_solve`, `parallel_solve_ode_pde_batch` for advection-diffusion and fluid transport.
- **`plasma_electrodynamics.py` / `plasma_sheath.py`**: `parallel_sparse_solve_cg`, `particle_mesh_forces`, `boris_push_step`, `barnes_hut_forces` for Poisson solves, sheath electric fields, and magnetized charged-particle motion.
- **`plasma_chemistry.py` / `etching_chemistry.py`**: `implicit_euler_step`, `solve_ode`, `parallel_fd_jacobian`, `graph_dijkstra`, `graph_connected_components` for stiff chemical kinetics and reaction networks.
- **`etching_particle_dynamics.py`**: `barnes_hut_forces`, `direct_nbody_forces`, `short_range_forces` (Yukawa, Lennard-Jones, soft-Coulomb), `build_radius_graph`, `boris_push_step`, `velocity_verlet_step`, `build_rotation_matrix_3d`, `apply_affine_transform`.
- **`etching_topography.py`**: `build_affine_matrix_3d`, `apply_affine_transform`, `build_radius_graph`, `graph_connected_components`, `graph_dijkstra` for surface geometry transforms and mesh/graph queries.
- **`solver_adapter.py`**: Dispatches numerical backends (`numerical_methods.py` and `numerical_methods_hpc.rs`).

---

## Layer 1: Linear Algebra & Differential Equations

### 1.1 Sparsity Calculator — `calculate_sparsity(matrix, zero_tol=1e-12, threshold=0.5)`
- **Equation (1.1)**:
  $$\text{density} = \frac{\operatorname{nnz}(|A_{ij}| > \tau)}{m \cdot n}, \qquad \text{sparsity\_ratio} = 1 - \text{density}, \qquad \text{is\_sparse} = (\text{sparsity\_ratio} \ge \text{threshold})$$
- **Inputs**: 2D dense or SciPy sparse matrix $A \in \mathbb{R}^{m \times n}$ or $\mathbb{C}^{m \times n}$, tolerance $\tau \ge 0$, threshold $\in [0, 1]$.
- **Outputs**: `SparsityResult(is_sparse, sparsity_ratio, density, nnz, total_elements)`.
- **Internal reuse**: Used by `invert_matrix` and Rust `implicit_euler_step` (linear-solve dispatch).

### 1.2 Singular Value Decomposition — `compute_svd(matrix, full_matrices=True)`
- **Equation (1.2)**:
  $$A = U \Sigma V^H, \qquad \Sigma = \operatorname{diag}(\sigma_1, \dots, \sigma_k), \quad \sigma_1 \ge \dots \ge \sigma_k \ge 0, \quad k = \min(m, n)$$
- **Method**: LAPACKE `dgesdd` (real) / `zgesdd` (complex).
- **Outputs**: `SVDResult(u, singular_values, vh)`.
- **Internal reuse**: Singular-value-only path (`jobz='N'`) is reused by `invert_dense_matrix` and `diagonalize_matrix` to detect singular matrices.

### 1.3 Dense Matrix Inverter — `invert_dense_matrix(matrix, singular_tol=1e-12)`
- **Equation (1.3)**: Computes $A^{-1}$ satisfying $A A^{-1} = I_n$ for non-singular $A \in \mathbb{R}^{n \times n}$ or $\mathbb{C}^{n \times n}$.
- **Method**: Verifies $\sigma_{\min} > \text{singular\_tol} \cdot \sigma_{\max}$ via `compute_svd`, then LAPACKE `getrf` + `getri`.
- **Outputs**: Dense `NDArray` $A^{-1}$.

### 1.4 Sparse Matrix Inverter — `invert_sparse_matrix(matrix, singular_tol=1e-12, zero_tol=0.0, num_threads=0)`
- **Equation (1.4)**: Solves $A \mathbf{x}_j = \mathbf{e}_j$ for $j = 1, \dots, n$ to assemble $A^{-1}$.
- **Method**: Exact partial-pivoting left-looking Rust `SparseLU` ($PA = LU$) followed by multicore triangular solves across columns.
- **Outputs**: `scipy.sparse.csc_matrix` $A^{-1}$.
- **Dispatcher**: `invert_matrix(matrix, ...)` calls `calculate_sparsity` and dispatches to `invert_sparse_matrix` or `invert_dense_matrix`.

### 1.5 Matrix Diagonalizer — `diagonalize_matrix(matrix, singular_tol=1e-12)`
- **Equation (1.5)**:
  $$A = P D P^{-1}, \qquad D = \operatorname{diag}(\lambda_1, \dots, \lambda_n)$$
- **Method**: Checks non-singularity of $A$ via `compute_svd`, computes eigenpairs via LAPACKE `dgeev` / `zgeev`, and computes $P^{-1}$ by reusing `invert_dense_matrix` (raises `LinAlgError` if $A$ is singular or defective).
- **Outputs**: `DiagonalizationResult(eigenvalues, diagonal, eigenvectors, eigenvectors_inv)`.

### 1.6 Single-Step ODE Updates for $\frac{dy}{dt} = f(y, t)$
All steppers accept scalar, 1D vector, or N-D field states `y`, time `t` $[\text{s}]$, and step size `dt` $[\text{s}]$:
- **Explicit Euler** — `explicit_euler_step(rhs, y, t, dt)` — **Eq. (1.6a)**:
  $$y_{n+1} = y_n + \Delta t \, f(y_n, t_n)$$
- **Implicit (Backward) Euler** — `implicit_euler_step(rhs, y, t, dt, jacobian=None, tol=1e-10, max_iter=50, fd_eps=1e-7)` — **Eq. (1.6b)**:
  $$G(y_{n+1}) = y_{n+1} - y_n - \Delta t \, f(y_{n+1}, t_n + \Delta t) = 0$$
  Solved in Rust via Newton-Raphson with $(I - \Delta t J_f)\Delta z = -G(z)$, reusing `calculate_sparsity` to dispatch `SparseLU` vs LAPACKE `dgesv`, and reusing finite-difference Jacobian estimation when `jacobian=None`.
- **Midpoint (RK2)** — `midpoint_step(rhs, y, t, dt)` — **Eq. (1.6c)** (reuses `explicit_euler_step` for $y_{\text{mid}}$):
  $$y_{\text{mid}} = y_n + \frac{\Delta t}{2} f(y_n, t_n), \qquad y_{n+1} = y_n + \Delta t \, f\!\left(y_{\text{mid}}, t_n + \frac{\Delta t}{2}\right)$$
- **Classical RK4** — `rk4_step(rhs, y, t, dt)` — **Eq. (1.6d)**:
  $$y_{n+1} = y_n + \frac{\Delta t}{6}(k_1 + 2 k_2 + 2 k_3 + k_4)$$

### 1.7 Simple ODE Solver — `solve_ode(rhs, y0, t_span, dt, method="rk4", ...)`
- Integrates scalar or multivariate $\frac{dy}{dt} = f(y, t)$ over `t_span = (t_start, t_end)` (forward or backward, clamping the final step to land exactly on `t_end`), reusing the four steppers above.
- **Outputs**: `ODESolution(t, y)`.

### 1.8 Semi-Discrete ODE-PDE Solver — `solve_ode_pde(spatial_operator, rhs, y0, t_span, dt, method="rk4", ...)`
- **Equation (1.8)**:
  $$\frac{dy}{dt} + L(y, t) = f(y, t) \quad \Longleftrightarrow \quad \frac{dy}{dt} = f(y, t) - L(y, t)$$
- **Inputs**: `spatial_operator` $L$ as a dense/sparse matrix or callable `L(y, t)`; optional source `rhs` $f(y, t)$ (`None` for homogeneous PDE).
- **Internal reuse**: Homogeneous matrix systems (`rhs=None`) run 100% in Rust with zero Python callbacks, reusing `parallel_sparse_matvec` (explicit methods) or a shared `SparseLU` factorization of $(I + \Delta t L)$ (`implicit_euler`). Non-homogeneous/callable systems reuse `solve_ode`.

---

## Layer 2: Primitive Matrix Transformations

These primitives provide geometric and coordinate transformations in Rust and serve as building blocks for spatial graphs, octrees, Particle-Mesh grids, and electromagnetic particle pushers.

### 2.1 Dense Matrix Multiplication — `matmul_dense(a, b, num_threads=0)`
- **Equation (2.1)**: $C_{ij} = \sum_{p=1}^k A_{ip} B_{pj}$ for $A \in \mathbb{R}^{m \times k}, B \in \mathbb{R}^{k \times n}$ (multicore row-blocked `i-k-j` kernel).

### 2.2 Matrix Transpose — `transpose_dense(matrix)`
- **Equation (2.2)**: $(A^T)_{ji} = A_{ij}$ via cache-tiled transpose.

### 2.3 3D Rodrigues Rotation Matrix — `build_rotation_matrix_3d(axis, angle_rad)`
- **Equation (2.3)**: For unit axis $\hat{\mathbf{u}} = \mathbf{u} / \|\mathbf{u}\|_2$ and angle $\theta\ [\text{rad}]$:
  $$R(\hat{\mathbf{u}}, \theta) = I_3 + \sin(\theta) [\hat{\mathbf{u}}]_\times + (1 - \cos(\theta)) [\hat{\mathbf{u}}]_\times^2 \in SO(3)$$
  where $[\hat{\mathbf{u}}]_\times \mathbf{v} = \hat{\mathbf{u}} \times \mathbf{v}$.
- **Internal reuse**: Reused by `build_affine_matrix_3d` and `boris_push_step`.

### 2.4 3D Homogeneous Affine Matrix — `build_affine_matrix_3d(scale, axis, angle_rad, translation)`
- **Equation (2.4)**: Reuses `build_rotation_matrix_3d` to form:
  $$T = \begin{pmatrix} R(\hat{\mathbf{u}}, \theta)\operatorname{diag}(s_x, s_y, s_z) & \mathbf{t} \\ \mathbf{0}^T & 1 \end{pmatrix} \in \mathbb{R}^{4 \times 4}$$
- **Internal reuse**: Reused by `build_radius_graph`, `build_octree_graph`, and `particle_mesh_forces` to map world positions into cell/normalized/grid coordinates.

### 2.5 Batch 3D Affine Transform — `apply_affine_transform(transform_4x4, points, num_threads=0)`
- **Equation (2.5)**: Maps $\mathbf{x}_i \in \mathbb{R}^3$ ($i = 1, \dots, N$) in parallel via $\mathbf{x}'_i = T_{0:3, 0:3} \mathbf{x}_i + T_{0:3, 3}$.

### 2.6 Pairwise Euclidean Distance Matrix — `compute_pairwise_distance_matrix(x, y=None, box_lengths=None, num_threads=0)`
- **Equation (2.6)**:
  $$D_{ij} = \sqrt{\sum_{d=1}^{D} \Delta_{ij,d}^2}, \qquad \Delta_{ij,d} = \begin{cases} (x_{i,d} - y_{j,d}) - L_d \operatorname{round}\!\left(\frac{x_{i,d} - y_{j,d}}{L_d}\right), & L_d > 0 \\ x_{i,d} - y_{j,d}, & L_d = 0 \end{cases}$$

---

## Layer 3: Primitive Graph & Spatial Tree Algorithms

All graphs use square Compressed Sparse Row (CSR) adjacency representations (`scipy.sparse.csr_matrix` / Rust `CsrView`).

### 3.1 Breadth-First Search — `graph_bfs(adjacency, source)`
- Explores unweighted CSR graph level by level from `source`.
- **Outputs**: `BFSResult(order, distances, parents)` (`-1` for unreachable nodes).
- **Internal reuse**: Reused by `graph_connected_components`.

### 3.2 Iterative Depth-First Search — `graph_dfs(adjacency, source)`
- Stack-based DFS emitting both preorder and postorder visit sequences.
- **Outputs**: `DFSResult(preorder, postorder, parents)`.
- **Internal reuse**: Postorder sequence is directly reused by `build_octree_graph` (and therefore `barnes_hut_forces`) for bottom-up multipole aggregation.

### 3.3 Connected Components — `graph_connected_components(adjacency)`
- Partitions an undirected CSR graph into connected components by repeatedly calling `graph_bfs`.
- **Outputs**: `ConnectedComponentsResult(num_components, labels)`.

### 3.4 Dijkstra Shortest Paths — `graph_dijkstra(adjacency, source)`
- Binary min-heap single-source shortest paths for non-negative edge weights $w_{uv} \ge 0$.
- **Outputs**: `DijkstraResult(distances, parents)` (`inf` / `-1` for unreachable nodes).

### 3.5 Spatial Cell-List Radius Neighbor Graph — `build_radius_graph(positions, cutoff, box_lengths=None, num_threads=0)`
- **Equation (3.5)**: Directed/symmetric CSR graph with edge $(i, j)$ and weight $r_{ij}$ whenever $0 < r_{ij} \le r_c$ (supporting open and periodic minimum-image boxes).
- **Method**: Reuses `build_affine_matrix_3d` and `apply_affine_transform` to hash particles into 3D cells of width $\ge r_c$, then scans the 27 neighboring cells in parallel ($O(N)$ for bounded particle density).
- **Internal reuse**: Directly reused by `short_range_forces`.

### 3.6 3D Octree Graph & Multipole Aggregation — `build_octree_graph(positions, charges, max_leaf_size=1, num_threads=0)`
- **Method**:
  1. Reuses `build_affine_matrix_3d` + `apply_affine_transform` to normalize particle coordinates into $[0, 1]^3$ and recursively subdivides octants (capped at depth 32 to handle coincident particles safely) into an explicit CSR tree graph (`parent -> children`).
  2. Calls **`graph_dfs`** from root `0` to obtain exact bottom-up postorder.
  3. Aggregates around each node's absolute-charge-weighted center $\mathbf{r}_c = \frac{\sum |q_j| \mathbf{r}_j}{\sum |q_j|}$ (guaranteed inside the cell even for charge-neutral signed-charge plasma cells where $\sum q_j = 0$):
- **Equations (3.6a–c)** (monopole, dipole, traceless quadrupole around $\mathbf{r}_c$, shifted bottom-up via parallel-axis theorem):
  $$M = \sum_{j} q_j, \qquad \mathbf{p} = \sum_{j} q_j (\mathbf{r}_j - \mathbf{r}_c), \qquad Q_{\alpha\beta} = \sum_{j} q_j \left(3 \Delta r_{j,\alpha}\Delta r_{j,\beta} - \|\Delta \mathbf{r}_j\|^2 \delta_{\alpha\beta}\right)$$
- **Outputs**: `OctreeGraph(adjacency, cell_centers, half_widths, com, monopoles, dipoles, quadrupoles, leaf_counts)`.

---

## Layer 4: Particle-Based Interaction & Trajectory Methods

### 4.1 Direct Particle-Particle N-Body — `direct_nbody_forces(positions, charges, coupling=1.0, softening=0.0, num_threads=0)`
- **Equation (4.1)** (exact $O(N^2)$ reference, multicore):
  $$\mathbf{F}_i = k q_i \sum_{j \ne i} q_j \frac{\mathbf{r}_i - \mathbf{r}_j}{\left(\|\mathbf{r}_i - \mathbf{r}_j\|^2 + \varepsilon^2\right)^{3/2}}, \qquad \phi_i = k \sum_{j \ne i} \frac{q_j}{\sqrt{\|\mathbf{r}_i - \mathbf{r}_j\|^2 + \varepsilon^2}}$$
- **Outputs**: `ParticleInteractionResult(forces, potentials)`.

### 4.2 Barnes-Hut Octree Solver — `barnes_hut_forces(positions, charges, coupling=1.0, theta=0.5, softening=0.0, multipole_order=2, max_leaf_size=1, num_threads=0)`
- **Complexity**: $O(N \log N)$ (multicore across target particles).
- **Internal reuse**: Calls `Octree::build` (`apply_affine_transform` + postorder `graph_dfs`), then performs pruned iterative DFS on the octree CSR graph per particle $i$.
- **Opening criterion (Eq. 4.2a)**: Accept internal node $v$ of width $s_v = 2 h_v$ at distance $d = \|\mathbf{r}_i - \mathbf{r}_{c,v}\|$ when $\mathbf{r}_i \notin \text{box}(v)$ and $s_v / d < \theta$.
- **Multipole evaluation (Eq. 4.2b–c)** with $\mathbf{R} = \mathbf{r}_i - \mathbf{r}_{c,v}$ and $r = \sqrt{\|\mathbf{R}\|^2 + \varepsilon^2}$:
  $$\phi_v(\mathbf{r}_i) = k \left[\frac{M}{r} + \frac{\mathbf{p} \cdot \mathbf{R}}{r^3} + \frac{\mathbf{R}^T Q \mathbf{R}}{2 r^5}\right]$$
  $$\mathbf{E}_v(\mathbf{r}_i) = k \left[\frac{M \mathbf{R}}{r^3} + \left(\frac{3(\mathbf{p} \cdot \mathbf{R})\mathbf{R}}{r^5} - \frac{\mathbf{p}}{r^3}\right) + \left(\frac{5(\mathbf{R}^T Q \mathbf{R})\mathbf{R}}{2 r^7} - \frac{Q \mathbf{R}}{r^5}\right)\right], \qquad \mathbf{F}_i = q_i \sum_v \mathbf{E}_v(\mathbf{r}_i)$$
  `multipole_order` selects truncation at order `0` (monopole), `1` (+dipole), or `2` (+quadrupole).

### 4.3 Short-Range Cell-List Interactions — `short_range_forces(positions, cutoff, potential="yukawa", ...)`
- **Complexity**: $O(N)$ via `build_radius_graph` (reusing `apply_affine_transform`).
- **Supported potentials** (with $r = \sqrt{\|\mathbf{R}_{ij}\|^2 + \varepsilon^2}$, $U_i = \frac{1}{2}\sum_{j \in \mathcal{N}(i)} V_{ij}$):
  - **Yukawa / Debye-screened Coulomb (Eq. 4.3a)**:
    $$V_{ij} = k q_i q_j \frac{e^{-r/\lambda_D}}{r}, \qquad \mathbf{F}_{ij} = k q_i q_j \frac{e^{-r/\lambda_D}}{r^3}\left(1 + \frac{r}{\lambda_D}\right)\mathbf{R}_{ij}$$
  - **Lennard-Jones (Eq. 4.3b)**:
    $$V_{ij} = 4 \varepsilon_{\text{LJ}}\left[\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^6\right], \qquad \mathbf{F}_{ij} = \frac{24 \varepsilon_{\text{LJ}}}{r^2}\left[2\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^6\right]\mathbf{R}_{ij}$$
  - **Cutoff Soft-Coulomb (Eq. 4.3c)**:
    $$V_{ij} = \frac{k q_i q_j}{r}, \qquad \mathbf{F}_{ij} = \frac{k q_i q_j}{r^3}\mathbf{R}_{ij}$$

### 4.4 3D Particle-Mesh / Particle-in-Cell (CIC) — `particle_mesh_forces(positions, charges, box_min, box_max, grid_shape, coupling=1.0, ...)`
- **Equation (4.4)**: Solves the 3D discrete Poisson equation on uniform mesh $(N_x, N_y, N_z)$ with Dirichlet $\phi = 0$ on boundaries:
  $$-\nabla_h^2 \phi = 4\pi k \rho, \qquad \mathbf{E} = -\nabla_h \phi, \qquad \mathbf{F}_i = q_i \mathbf{E}(\mathbf{r}_i)$$
- **Internal reuse**: Reuses `build_affine_matrix_3d` + `apply_affine_transform` (world-to-grid mapping), Cloud-in-Cell (CIC) trilinear charge deposition, multicore `parallel_sparse_solve_cg` (7-point SPD Laplacian Poisson solve), central finite differences, and parallel CIC field gather.
- **Outputs**: `ParticleMeshResult(forces, potentials, cg_iterations)`.

### 4.5 Boris Electromagnetic Pusher — `boris_push_step(positions, velocities, charges, masses, e_field, b_field, dt, num_threads=0)`
- **Equation (4.5)**: Integrates $m \frac{d\mathbf{v}}{dt} = q(\mathbf{E} + \mathbf{v} \times \mathbf{B})$ with exact kinetic-energy conservation in pure magnetic fields:
  $$\mathbf{v}^- = \mathbf{v}_n + \frac{q \Delta t}{2m}\mathbf{E}, \qquad \mathbf{v}^+ = R\!\left(\hat{\mathbf{b}},\, -2\arctan\!\left(\frac{q\|\mathbf{B}\|\Delta t}{2m}\right)\right)\mathbf{v}^-, \qquad \mathbf{v}_{n+1} = \mathbf{v}^+ + \frac{q \Delta t}{2m}\mathbf{E}, \qquad \mathbf{r}_{n+1} = \mathbf{r}_n + \Delta t\,\mathbf{v}_{n+1}$$
- **Internal reuse**: Reuses `build_rotation_matrix_3d` (Rodrigues $SO(3)$ rotation) in parallel across particles.
- **Outputs**: `ParticleStateStep(positions, velocities)`.

### 4.6 Symplectic Velocity Verlet Stepper — `velocity_verlet_step(positions, velocities, masses, dt, force_fn, forces_curr=None, num_threads=0)`
- **Equation (4.6)**:
  $$\mathbf{v}_{n+1/2} = \mathbf{v}_n + \frac{\Delta t}{2m}\mathbf{F}_n, \qquad \mathbf{r}_{n+1} = \mathbf{r}_n + \Delta t\,\mathbf{v}_{n+1/2}, \qquad \mathbf{v}_{n+1} = \mathbf{v}_{n+1/2} + \frac{\Delta t}{2m}\mathbf{F}(\mathbf{r}_{n+1})$$
- **Outputs**: `VelocityVerletStep(positions, velocities, forces)`.

---

## Multicore HPC Routines (see `NUMERICAL_METHODS_HPC.md`)

Also exposed in `numerical_methods.py`:
- `parallel_sparse_matvec`, `parallel_sparse_solve_cg`, `parallel_sparse_solve_bicgstab`, `parallel_sparse_lu_solve`, `parallel_solve_ode_pde_batch`, `parallel_fd_jacobian`.
