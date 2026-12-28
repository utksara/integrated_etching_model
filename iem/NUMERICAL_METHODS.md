
# Instructions
- The core code has to be written in rust but should be callable by python in numerical_methods.py. Essentially numerical_methods.py around core rust functions
- Use existing library like LAPAC and others wherever suitable
- Intead of re-writing function, re-use them internally as much as possible


# Functions

- Matrix diagonalizer : given a non singular square matrix A, perform eigenvalue decompositon and diagonalization of it

- SVD : performs singular value decomposition of any given matrix

- Dense inverter : Perform matrix inversion of any given dense matrix A

- Sparse inverter : Performs matrix inversion of any given sparse matrix A

- sparsity calculator : Check if a given matrix is sparse

- Explicit eular update : performs explicit euler update on any give ODE of form dy/dt = f(y,t)

- Implicit eular update : performs explicit euler update on any give ODE of form dy/dt = f(y,t)

- Rk4 update : performs  Rk4 update on any give ODE of form dy/dt = f(y,t)

- Mid point update : performs  mid point update on any give ODE of form dy/dt = f(y,t)

- Simple ODE-Solvers - solve ODE of form dy/dt = f(y,t) where y can be multivariate

- ODE-PDE solver - solve ODE-PDE of form dy/dt  + 
