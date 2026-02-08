
# %%
# import necessary libraries
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import scipy.linalg
import pandas as pd

# %%
# Implementing the Finite Differencing Method for the Time-Independent Schrödinger Equation of a single particle in a radial potential.
# It works by constructing the M matrix and solving the eigenvalue problem M u = e u.

def finite_differencing_method(V: callable, l: int, R: float, K: int):
    """
    Solves the radial Schrödinger equation using the finite differencing method.
    
    Parameters:
    V : function
        The potential function V(r).
    l : int
        The angular momentum quantum number.
    R : float
        The maximum radius to consider.
    K : int
        The number of grid points.
    
    Returns:
    energies : list
        The computed energy eigenvalues.
    wavefunctions : list
        The values of the wavefunctions at the grid points (u(r_0), u(r_1), ..., u(r_K)).
    """
    # Defining the radial grid
    r = np.linspace(0, R, K+1) # grid points from 0 to R, inclusive
    dr = R / K # step size, corresponding to the Delta in the instructions

    def W(r, l):
        """Implementation of the W function as defined in the instructions."""
        return V(r) + l * (l + 1) / (2 * r**2)

    # Constructing the M matrix
    M = np.zeros((K, K))

    # Handling the first row separately to account for the boundary condition at r=0
    M[0,0] = 1 / dr**2 + W(r[1], l)
    M[0, 1] = -1 / (2*dr**2)

    # Handling the interior rows of the M matrix
    for i in range(1, K-1):
        M[i, i-1] = -1 / (2*dr**2)
        M[i, i] = 1 / dr**2 + W(r[i+1], l)
        M[i, i+1] = -1 / (2*dr**2)

    # Handling the last row separately to account for the boundary condition at r=R
    M[K-1, K-2] = -1 / (2*dr**2)
    M[K-1, K-1] = 1 / dr**2 + W(r[K], l)

    # Solving the eigenvalue problem M u = e u
    energies, wavefunctions = np.linalg.eig(M)

    # Sorting the energies and corresponding wavefunctions
    sorted_idx = energies.argsort()
    energies = energies[sorted_idx]
    wavefunctions = wavefunctions[:, sorted_idx]

    # inserting u(0) = 0 into the wavefunction array.
    wavefunctions = np.vstack((np.zeros((1, wavefunctions.shape[1])), wavefunctions))

    return energies, wavefunctions

# %%
# Implementing the Numerov Method for the Time-Independent Schrödinger Equation of a single particle in a radial potential.
# It works by constructing the H,N matrices and solving the generalized eigenvalue problem H u = e N u.

def numerov_method(V: callable, l: int, R: float, K: int):
    """
    Solves the radial Schrödinger equation using the Numerov method.
    
    Parameters:
    V : function
        The potential function V(r).
    l : int
        The angular momentum quantum number.
    R : float
        The maximum radius to consider.
    K : int
        The number of grid points.
    
    Returns:
    energies : list
        The computed energy eigenvalues.
    wavefunctions : list
        The values of the wavefunctions at the grid points (u(r_0), u(r_1), ..., u(r_K)).
    """
    # Defining the radial grid
    r = np.linspace(0, R, K+1) # grid points from 0 to R, inclusive
    dr = R / K # step size, corresponding to the Delta in the instructions

    def W(r, l):
        """Implementation of the W function as defined in the instructions."""
        return V(r) + l * (l + 1) / (2 * r**2)

    # Constructing the H and N matrices
    H = np.zeros((K, K))
    N = np.zeros((K, K))

    # Handling the first row separately to account for the boundary condition at r=0
    H[0,0] = 1 / dr**2 + 5/6 * W(r[1], l)
    H[0, 1] = -1 / (2*dr**2) + 1/12 * W(r[2], l)
    N[0,0] = 5/6
    N[0, 1] = 1/12

    # Handling the interior rows of the H and N matrices
    for i in range(1, K-1):
        H[i, i-1] = -1 / (2*dr**2) + 1/12 * W(r[i], l)
        H[i, i] = 1 / dr**2 + 5/6 * W(r[i+1], l)
        H[i, i+1] = -1 / (2*dr**2) + 1/12 * W(r[i+2], l)
        N[i, i-1] = 1/12
        N[i, i] = 5/6
        N[i, i+1] = 1/12

    # Handling the last row separately to account for the boundary condition at r=R
    H[K-1, K-2] = -1 / (2*dr**2) + 1/12 * W(r[K-1], l)
    H[K-1, K-1] = 1 / dr**2 + 5/6 * W(r[K], l)
    N[K-1, K-2] = 1/12
    N[K-1, K-1] = 5/6

    # Solving the generalized eigenvalue problem H u = e N u
    # energies, wavefunctions = np.linalg.eig(np.linalg.solve(N, H)) # This is what copilot suggested, but it is less efficient and less stable. Instead, we will use the scipy.linalg.eigh function, which is specifically designed for solving generalized eigenvalue problems.

    energies, wavefunctions = scipy.linalg.eigh(H, N)
 
    # Sorting the energies and corresponding wavefunctions
    sorted_idx = energies.argsort()
    energies = energies[sorted_idx]
    wavefunctions = wavefunctions[:, sorted_idx]

    # normalizig the wavefunctions using the Simpson's rule for numerical integration
    for i in range(wavefunctions.shape[1]):
        u = wavefunctions[:, i]
        integral_approx = 1/2 * dr * np.sum(np.abs(u[1:]**2) + np.abs(u[:-1]**2))
        norm = np.sqrt(integral_approx)
        wavefunctions[:, i] /= norm

    # inserting u(0) = 0 into the wavefunction array (boundary condition at r=0)
    wavefunctions = np.vstack((np.zeros((1, wavefunctions.shape[1])), wavefunctions))
    return energies, wavefunctions

# %% [markdown]
# # Task 1 - Harmonic Oscillator
# In this task, we are going to apply the finite differencing & Numerov methods to solve the radial Schrödinger equation for a particle in an Harmonic Oscillator potential with R=0, l=0 and K = 40, 80, 120, 240, 480, 600.

# %% [markdown]
# ### Energy & Wavefunction calculation

# %%
# Defining the potential function for the Harmonic Oscillator
def harmonic_oscillator_potential(r):
    """Returns the potential energy of a harmonic oscillator at a given radius r."""
    k = 1.0 # force constant
    return 0.5 * r**2 # V(r) = 1/2 k r^2, with k=1 in natural units

# Defining problem parameters and running the methods for the harmonic oscillator potential
R = 10 # maximum radius to consider
l = 0 # angular momentum quantum number for the s-wave
K_values = [40, 80, 120, 240, 480, 600]
ground_state_energies_fd = []
ground_state_energies_numerov = []
ground_state_theoretical = 1.5 # The theoretical spectrum of the 3D harmonic oscillator is e = (2n + l + 3/2).
ground_state_wavefunctions_fd = []
ground_state_wavefunctions_numerov = []

for K in K_values:
    energies_fd, wavefunctions_fd = finite_differencing_method(harmonic_oscillator_potential, l=l, R=R, K=K)
    energies_numerov, wavefunctions_numerov = numerov_method(harmonic_oscillator_potential, l=l, R=R, K=K)

    ground_state_energy_fd = energies_fd[0]
    ground_state_energy_numerov_zero_order = energies_numerov[0]
    ground_state_wavefunction_fd = wavefunctions_fd[:, 0]
    ground_state_wavefunction_numerov = wavefunctions_numerov[:, 0]

    ground_state_energies_fd.append(ground_state_energy_fd)
    ground_state_energies_numerov.append(ground_state_energy_numerov_zero_order)
    ground_state_wavefunctions_fd.append(ground_state_wavefunction_fd)
    ground_state_wavefunctions_numerov.append(ground_state_wavefunction_numerov)

    # Sanity check for the energies of the first 5 energy levels for both methods
    print(f"K={K}:")
    print("Theoretical energies:", [2 * n + 3/2 for n in range(5)]) 
    print("Finite Differencing Method Energies:", energies_fd[:5]) # Print the first 5 energy levels
    print("Numerov Method Energies:", energies_numerov[:5]) # Print the first 5 energy levels
    print()


# %% [markdown]
# ### Comparison of the ground-state wavefunctions
# The wave function for the radial part of the 3D harmonic oscillator is given by:
# \begin{equation}
#     \psi(r) = \frac{1}{\pi^{0.25}} e^{-\frac{r^2}{2}} \Rightarrow u(r) = \frac{r}{\pi^{0.25}} e^{-\frac{r^2}{2}}
# \end{equation}
# with the known energy spectrum of:
# \begin{equation}
#     \epsilon_n = 2n + l + \frac{3}{2}
# \end{equation}
# in the following code cell we plot this wavefunction approximations using finite differencing & Numerov (for different values of K) and compare both to the theoretical wavefunction given above.

# %%
# Plotting the ground state wavefunctions for both methods and comparing them to the theoretical wavefunction of the 3D harmonic oscillator.


from turtle import color
colors = plt.cm.rainbow(np.linspace(0, 1, len(K_values)))

plt.figure(figsize=(12, 6))
for i, K in enumerate(K_values):
    r = np.linspace(0, R, K+1)
    plt.plot(r, ground_state_wavefunctions_fd[i], label=f'Finite Differencing K={K}', linestyle='dotted', color=colors[i])
    plt.plot(r, ground_state_wavefunctions_numerov[i], label=f'Numerov K={K}', linestyle='dashed', color=colors[i])

# Theoretical wavefunction for the 3D harmonic oscillator (l=0, n=0)
r = np.linspace(0, R, 1000)
u_theoretical = (1/np.pi)**(1/4) * np.exp(-r**2/2) * r
plt.plot(r, u_theoretical, label='Theoretical', linestyle='solid', color = 'black')

plt.xlabel('r')
plt.ylabel('Wavefunction')
plt.title('Ground State Wavefunctions of the 3D Harmonic Oscillator')
plt.legend(loc='upper right')
plt.show()

# %% [markdown]
# ### Convergence Analysis
# Now, we are going to analyze the convergence rate of the ground-state energies produced by both methods. For that, we are going to create a log-log plot of the residual error:
# \begin{equation}
#     \eta(K) = |\epsilon(K) - \frac{3}{2}|
# \end{equation}

# %%
# Creating a table to compare the ground state energies obtained from both methods with the theoretical value, and calculating the residual error for each method in log-log plot.

import pandas as pd
data = {
    'K': K_values,
    'Ground State Energy (Finite Differencing)': ground_state_energies_fd,
    'Ground State Energy (Numerov)': ground_state_energies_numerov,
    'Residual Error (Finite Differencing)': [abs(energy - ground_state_theoretical) for energy in ground_state_energies_fd],
    'Residual Error (Numerov)': [abs(energy - ground_state_theoretical) for energy in ground_state_energies_numerov]
}

# printing the table
df = pd.DataFrame(data)
print(df.to_string(index=False))

# fitting the residual error to a power law to find the convergence rate for both methods
# We can use a trick - we can fit a linear model to the log-log data.

K_values_log = np.log(df['K'])
numerov_residuals = df['Residual Error (Numerov)']
fd_residuals = df['Residual Error (Finite Differencing)']
log_K = np.log(df['K'])
log_numerov_residuals = np.log(numerov_residuals)
log_fd_residuals = np.log(fd_residuals)


numerov_slope, numerov_intercept = np.polyfit(log_K, log_numerov_residuals, 1)
fd_slope, fd_intercept = np.polyfit(log_K, log_fd_residuals, 1)
print("*" * 50)
print("Convergence Rates:")
print(f"Convergence rate for Numerov method: {numerov_slope:.2f}")
print(f"Convergence rate for Finite Differencing method: {fd_slope:.2f}")


# plotting the linear fit to the log-log data to show the convergence rate for both methods
plt.figure(figsize=(12, 6))
plt.scatter(K_values, numerov_residuals, label='Numerov Residuals', marker='x', color='blue')
plt.scatter(K_values, fd_residuals, label='Finite Differencing Residuals', marker='x', color='red')
plt.plot(K_values, np.exp(numerov_intercept) * K_values**numerov_slope, label=f'Numerov Fit (q={np.abs(numerov_slope):.2f})', linestyle='dashed', color='blue')
plt.plot(K_values, np.exp(fd_intercept) * K_values**fd_slope, label=f'Finite Differencing Fit (q={np.abs(fd_slope):.2f})', linestyle='dashed', color='red')
plt.xlabel('K')
plt.ylabel('Residual Error')
plt.xscale('log')
plt.yscale('log')
plt.title('Convergence Rate of Ground State Energy')
plt.legend()
plt.show()


# %% [markdown]
# # !!! Explain about q.

# %% [markdown]
# # Task 2 - Columb Potential
# In this task, we are going to apply the finite differencing & Numerov methods to solve the radial Schrödinger equation for a particle in a \textbf{Columb Potential} of:
# \begin{equation}
#     V(r) = -\frac{1}{r}
# \end{equation}
# 
# with the known energy spectrum of:
# \begin{equation}
#     \epsilon_n = -\frac{1}{2n^2}
# \end{equation}
# 

# %% [markdown]
# ### Energy & Wavefunction calculation

# %%
# Defining the potential function for the Coulomb Potential
def coulomb_potential(r):
    """Returns the potential energy of a Coulomb potential at a given radius r."""
    Z = 1.0 # atomic number
    return -Z / r # V(r) = -Z/r, with Z=1 in natural units

# Defining problem parameters and running the methods for the Coulomb potential
R = 50 # maximum radius to consider
l = 0 # angular momentum quantum number for the s-wave
K_values = [40, 80, 120, 240, 480, 600]
ground_state_energies_fd_coulomb = []
ground_state_energies_numerov_coulomb_zero_order = []
ground_state_theoretical_coulomb = -0.5 # The theoretical spectrum of the hydrogen atom is e = -0.5 / n^2
ground_state_wavefunctions_fd_coulomb = []
ground_state_wavefunctions_numerov_coulomb_zero_order = []

for K in K_values:
    energies_fd, wavefunctions_fd = finite_differencing_method(coulomb_potential, l=l, R=R, K=K)
    energies_numerov, wavefunctions_numerov = numerov_method(coulomb_potential, l=l, R=R, K=K)

    ground_state_energy_fd = energies_fd[0]
    ground_state_energy_numerov_zero_order = energies_numerov[0]
    ground_state_wavefunction_fd = wavefunctions_fd[:, 0]
    ground_state_wavefunction_numerov = wavefunctions_numerov[:, 0]

    ground_state_energies_fd_coulomb.append(ground_state_energy_fd)
    ground_state_energies_numerov_coulomb_zero_order.append(ground_state_energy_numerov_zero_order)
    ground_state_wavefunctions_fd_coulomb.append(ground_state_wavefunction_fd)
    ground_state_wavefunctions_numerov_coulomb_zero_order.append(ground_state_wavefunction_numerov)

    # Sanity check for the energies of the first 5 energy levels for both methods
    print(f"K={K}:")
    print("Theoretical energies:", [-0.5 / n**2 for n in range(1, 6)]) 
    print("Finite Differencing Method Energies:", energies_fd[:5]) # Print the first 5 energy levels
    print("Numerov Method Energies:", energies_numerov[:5]) # Print the first 5 energy levels
    print()

# %% [markdown]
# ### Comparison of the ground-state wavefunctions
# The wave function for the radial part of the Hydrogen atom is given by (in units where $a_0 = 1$):
# \begin{equation}
#     \psi(r) = 2 e^{-r} \Rightarrow u(r) = 2r e^{-r}
# \end{equation}
# in the following code cell we plot this wavefunction approximations using finite differencing & Numerov (for different values of K) and compare both to the theoretical wavefunction given above.

# %%
# Plotting the ground state wavefunctions for both methods and comparing them to the theoretical wavefunction of the hydrogen atom.

colors = plt.cm.rainbow(np.linspace(0, 1, len(K_values)))

plt.figure(figsize=(12, 6))
for i, K in enumerate(K_values):
    r = np.linspace(0, R, K+1)
    plt.plot(r, ground_state_wavefunctions_fd_coulomb[i], label=f'Finite Differencing K={K}', linestyle='dotted', color=colors[i])
    plt.plot(r, ground_state_wavefunctions_numerov_coulomb_zero_order[i], label=f'Numerov K={K}', linestyle='dashed', color=colors[i])

# Theoretical wavefunction for the hydrogen atom (l=0, n=0)
r = np.linspace(0, R, 1000)
u_theoretical = 2 * np.exp(-r) * r
plt.plot(r, u_theoretical, label='Theoretical', linestyle='solid', color = 'black')

plt.xlabel('r')
plt.ylabel('Wavefunction')
plt.title('Ground State Wavefunctions of the Hydrogen Atom')
plt.legend(loc='upper right')
plt.show()

# %% [markdown]
# ### Convergence Analysis
# As, we are going to analyze the convergence rate of the ground-state energies produced by both methods. For that, we are going to create a log-log plot of the residual error:
# \begin{equation}
#     \eta(K) = |\epsilon(K) + \frac{1}{2}|
# \end{equation}

# %%
# Creating a table to compare the ground state energies obtained from both methods with the theoretical value, and calculating the residual error for each method in log-log plot.

import pandas as pd
data = {
    'K': K_values,
    'Ground State Energy (Finite Differencing)': ground_state_energies_fd_coulomb,
    'Ground State Energy (Numerov)': ground_state_energies_numerov_coulomb_zero_order,
    'Residual Error (Finite Differencing)': [abs(energy - ground_state_theoretical_coulomb) for energy in ground_state_energies_fd_coulomb],
    'Residual Error (Numerov)': [abs(energy - ground_state_theoretical_coulomb) for energy in ground_state_energies_numerov_coulomb_zero_order]
}

# printing the table
df = pd.DataFrame(data)
print(df.to_string(index=False))

# fitting the residual error to a power law to find the convergence rate for both methods
# We can use a trick - we can fit a linear model to the log-log data.

K_values_log = np.log(df['K'])
numerov_residuals = df['Residual Error (Numerov)']
fd_residuals = df['Residual Error (Finite Differencing)']
log_K = np.log(df['K'])
log_numerov_residuals = np.log(numerov_residuals)
log_fd_residuals = np.log(fd_residuals)


numerov_slope, numerov_intercept = np.polyfit(log_K, log_numerov_residuals, 1)
fd_slope, fd_intercept = np.polyfit(log_K, log_fd_residuals, 1)
print("*" * 50)
print("Convergence Rates:")
print(f"Convergence rate for Numerov method: {numerov_slope:.2f}")
print(f"Convergence rate for Finite Differencing method: {fd_slope:.2f}")


# plotting the linear fit to the log-log data to show the convergence rate for both methods
plt.figure(figsize=(12, 6))
plt.scatter(K_values, numerov_residuals, label='Numerov Residuals', marker='x', color='blue')
plt.scatter(K_values, fd_residuals, label='Finite Differencing Residuals', marker='x', color='red')
plt.plot(K_values, np.exp(numerov_intercept) * K_values**numerov_slope, label=f'Numerov Fit (q={np.abs(numerov_slope):.2f})', linestyle='dashed', color='blue')
plt.plot(K_values, np.exp(fd_intercept) * K_values**fd_slope, label=f'Finite Differencing Fit (q={np.abs(fd_slope):.2f})', linestyle='dashed', color='red')
plt.xlabel('K')
plt.ylabel('Residual Error')
plt.xscale('log')
plt.yscale('log')
plt.title('Convergence Rate of Ground State Energy')
plt.legend()
plt.show()


# %% [markdown]
# ### Same calculation for $l = 1,2$

# %%
# Calculate the energies and wavefunctions for the states with l=1,2 for both methods

l_values = [1, 2]
K_values = [40, 80, 120, 240, 480, 600]
R = 50

# Store results for each l value
results = {}

for l in l_values:
    ground_state_energies_fd = []
    ground_state_energies_numerov = []
    ground_state_wavefunctions_fd = []
    ground_state_wavefunctions_numerov = []
    
    # Theoretical ground state energy for hydrogen: E = -1/(2n^2) where n = l+1 for the lowest state
    n_ground = l + 1
    ground_state_theoretical = -0.5 / n_ground**2
    
    for K in K_values:
        energies_fd, wavefunctions_fd = finite_differencing_method(coulomb_potential, l=l, R=R, K=K)
        energies_numerov, wavefunctions_numerov = numerov_method(coulomb_potential, l=l, R=R, K=K)

        ground_state_energies_fd.append(energies_fd[0])
        ground_state_energies_numerov.append(energies_numerov[0])
        ground_state_wavefunctions_fd.append(wavefunctions_fd[:, 0])
        ground_state_wavefunctions_numerov.append(wavefunctions_numerov[:, 0])

    results[l] = {
        'energies_fd': ground_state_energies_fd,
        'energies_numerov': ground_state_energies_numerov,
        'wavefunctions_fd': ground_state_wavefunctions_fd,
        'wavefunctions_numerov': ground_state_wavefunctions_numerov,
        'theoretical_energy': ground_state_theoretical
    }
    
    print(f"l={l}, Theoretical Ground State Energy: {ground_state_theoretical:.6f}")
    print(f"  FD energies: {[f'{e:.6f}' for e in ground_state_energies_fd]}")
    print(f"  Numerov energies: {[f'{e:.6f}' for e in ground_state_energies_numerov]}")
    print()

# --- Plot 1: Wavefunction comparison for l=1 and l=2 ---
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
colors = plt.cm.rainbow(np.linspace(0, 1, len(K_values)))

# Theoretical wavefunctions for hydrogen (u(r) = r*R(r))
# For n=2, l=1 (2p): u(r) ∝ r^2 * exp(-r/2)
# For n=3, l=2 (3d): u(r) ∝ r^3 * exp(-r/3)

for idx, l in enumerate(l_values):
    ax = axes[idx]
    n_ground = l + 1
    
    for i, K in enumerate(K_values):
        r = np.linspace(0, R, K+1)
        ax.plot(r, results[l]['wavefunctions_fd'][i], linestyle='dotted', color=colors[i], label=f'FD K={K}')
        ax.plot(r, results[l]['wavefunctions_numerov'][i], linestyle='dashed', color=colors[i], label=f'Numerov K={K}')
    
    # Theoretical wavefunction (normalized)
    r_theory = np.linspace(0.01, R, 1000)
    if l == 1:
        # 2p state: u(r) = r * R_21(r), R_21 = (1/(2*sqrt(6))) * r * exp(-r/2)
        u_theory = r_theory**2 * np.exp(-r_theory / 2)
    elif l == 2:
        # 3d state: u(r) = r * R_32(r), R_32 ∝ r^2 * exp(-r/3)
        u_theory = r_theory**3 * np.exp(-r_theory / 3)
    
    # Normalize theoretical wavefunction
    dr = r_theory[1] - r_theory[0]
    norm = np.sqrt(np.trapezoid(u_theory**2, r_theory))
    u_theory /= norm
    
    ax.plot(r_theory, u_theory, 'k-', linewidth=2, label='Theoretical')
    ax.set_xlabel('r')
    ax.set_ylabel('u(r)')
    ax.set_title(f'Ground State Wavefunction (l={l}, n={n_ground})')
    ax.legend(loc='upper right', fontsize=8)
    ax.set_xlim(0, 30)

plt.tight_layout()
plt.show()

# --- Plot 2: Convergence analysis for l=1 and l=2 ---
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for idx, l in enumerate(l_values):
    ax = axes[idx]
    theoretical = results[l]['theoretical_energy']
    
    residuals_fd = [abs(e - theoretical) for e in results[l]['energies_fd']]
    residuals_numerov = [abs(e - theoretical) for e in results[l]['energies_numerov']]
    
    # Fit power law
    log_K = np.log(K_values)
    log_fd = np.log(residuals_fd)
    log_numerov = np.log(residuals_numerov)
    
    fd_slope, fd_intercept = np.polyfit(log_K, log_fd, 1)
    numerov_slope, numerov_intercept = np.polyfit(log_K, log_numerov, 1)
    
    # Plot
    ax.scatter(K_values, residuals_fd, marker='x', color='red', s=100, label='FD Residuals')
    ax.scatter(K_values, residuals_numerov, marker='x', color='blue', s=100, label='Numerov Residuals')
    
    K_fit = np.array(K_values)
    ax.plot(K_fit, np.exp(fd_intercept) * K_fit**fd_slope, 'r--', label=f'FD Fit (q={abs(fd_slope):.2f})')
    ax.plot(K_fit, np.exp(numerov_intercept) * K_fit**numerov_slope, 'b--', label=f'Numerov Fit (q={abs(numerov_slope):.2f})')
    
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('K')
    ax.set_ylabel('Residual Error')
    ax.set_title(f'Convergence Rate (l={l}, E_theo={theoretical:.4f})')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
# # Explanation!!! about q values \& l = 1,2 conclusions

# %% [markdown]
# # Task 3 - First order correction to Numerov method
# We will first implement a new version of the method \texttt{numerov_method} to include the first-order correction (which corresponds to the change of the first entry in the definition of the $H$ matrix).

# %%
# Implementing the Numerov Method for the Time-Independent Schrödinger Equation of a single particle in a radial potential.
# It works by constructing the H,N matrices and solving the generalized eigenvalue problem H u = e N u.

def numerov_method_first_order(V: callable, l: int, R: float, K: int, alpha: int):
    """
    Solves the radial Schrödinger equation using the Numerov method.
    
    Parameters:
    V : function
        The potential function V(r).
    l : int
        The angular momentum quantum number.
    R : float
        The maximum radius to consider.
    K : int
        The number of grid points.
    alpha : int
        Assuming that the potential function W ~ -alpha / r as r -> 0, this parameter is used to handle the singularity at r=0 in the Numerov method, and add a first-order correction to account for the singularity
    
    Returns:
    energies : list
        The computed energy eigenvalues.
    wavefunctions : list
        The values of the wavefunctions at the grid points (u(r_0), u(r_1), ..., u(r_K)).
    """
    # Defining the radial grid
    r = np.linspace(0, R, K+1) # grid points from 0 to R, inclusive
    dr = R / K # step size, corresponding to the Delta in the instructions

    def W(r, l):
        """Implementation of the W function as defined in the instructions."""
        return V(r) + l * (l + 1) / (2 * r**2)

    # Constructing the H and N matrices
    H = np.zeros((K, K))
    N = np.zeros((K, K))

    # Handling the first row separately to account for the boundary condition at r=0
    H[0,0] = 1 / dr**2 + 5/6 * W(r[1], l) - 1/12 * alpha / dr # The correction
    H[0, 1] = -1 / (2*dr**2) + 1/12 * W(r[2], l)
    N[0,0] = 5/6
    N[0, 1] = 1/12

    # Handling the interior rows of the H and N matrices
    for i in range(1, K-1):
        H[i, i-1] = -1 / (2*dr**2) + 1/12 * W(r[i], l)
        H[i, i] = 1 / dr**2 + 5/6 * W(r[i+1], l)
        H[i, i+1] = -1 / (2*dr**2) + 1/12 * W(r[i+2], l)
        N[i, i-1] = 1/12
        N[i, i] = 5/6
        N[i, i+1] = 1/12

    # Handling the last row separately to account for the boundary condition at r=R
    H[K-1, K-2] = -1 / (2*dr**2) + 1/12 * W(r[K-1], l)
    H[K-1, K-1] = 1 / dr**2 + 5/6 * W(r[K], l)
    N[K-1, K-2] = 1/12
    N[K-1, K-1] = 5/6

    # Solving the generalized eigenvalue problem H u = e N u
    # energies, wavefunctions = np.linalg.eig(np.linalg.solve(N, H)) # This is what copilot suggested, but it is less efficient and less stable. Instead, we will use the scipy.linalg.eigh function, which is specifically designed for solving generalized eigenvalue problems.

    energies, wavefunctions = scipy.linalg.eigh(H, N)
 
    # Sorting the energies and corresponding wavefunctions
    sorted_idx = energies.argsort()
    energies = energies[sorted_idx]
    wavefunctions = wavefunctions[:, sorted_idx]

    # normalizig the wavefunctions using the Simpson's rule for numerical integration
    for i in range(wavefunctions.shape[1]):
        u = wavefunctions[:, i]
        integral_approx = 1/2 * dr * np.sum(np.abs(u[1:]**2) + np.abs(u[:-1]**2))
        norm = np.sqrt(integral_approx)
        wavefunctions[:, i] /= norm

    # inserting u(0) = 0 into the wavefunction array (boundary condition at r=0)
    wavefunctions = np.vstack((np.zeros((1, wavefunctions.shape[1])), wavefunctions))
    return energies, wavefunctions

# %% [markdown]
# Repeating the discussion about the hydrogen atom with $l=0$ for the first order-numerov calculation, now while comparing the 0'th & 1'st order Numerov methods to the Finite Differencing methods.

# %%
# Defining the potential function for the Coulomb Potential
def coulomb_potential(r):
    """Returns the potential energy of a Coulomb potential at a given radius r."""
    Z = 1.0 # atomic number
    return -Z / r # V(r) = -Z/r, with Z=1 in natural units

# Defining problem parameters and running the methods for the Coulomb potential
R = 50 # maximum radius to consider
l = 0 # angular momentum quantum number for the s-wave
K_values = [40, 80, 120, 240, 480, 600]
ground_state_energies_fd_coulomb = []
ground_state_energies_numerov_coulomb_zero_order = []
ground_state_energies_numerov_coulomb_first_order = []
ground_state_theoretical_coulomb = -0.5 # The theoretical spectrum of the hydrogen atom is e = -0.5 / n^2
ground_state_wavefunctions_fd_coulomb = []
ground_state_wavefunctions_numerov_coulomb_zero_order = []
ground_state_wavefunctions_numerov_coulomb_first_order = []

for K in K_values:
    energies_fd, wavefunctions_fd = finite_differencing_method(coulomb_potential, l=l, R=R, K=K)
    energies_numerov_zero_order, wavefunctions_numerov_zero_order = numerov_method(coulomb_potential, l=l, R=R, K=K)
    energies_numerov_first_order, wavefunctions_numerov_first_order = numerov_method_first_order(coulomb_potential, l=l, R=R, K=K, alpha=2)

    ground_state_energy_fd = energies_fd[0]
    ground_state_energy_numerov_zero_order = energies_numerov_zero_order[0]
    ground_state_energy_numerov_first_order = energies_numerov_first_order[0]
    ground_state_wavefunction_fd = wavefunctions_fd[:, 0]
    ground_state_wavefunction_numerov_zero_order = wavefunctions_numerov_zero_order[:, 0]
    ground_state_wavefunction_numerov_first_order = wavefunctions_numerov_first_order[:, 0]

    ground_state_energies_fd_coulomb.append(ground_state_energy_fd)
    ground_state_energies_numerov_coulomb_zero_order.append(ground_state_energy_numerov_zero_order)
    ground_state_energies_numerov_coulomb_first_order.append(ground_state_energy_numerov_first_order)
    ground_state_wavefunctions_fd_coulomb.append(ground_state_wavefunction_fd)
    ground_state_wavefunctions_numerov_coulomb_zero_order.append(ground_state_wavefunction_numerov_zero_order)
    ground_state_wavefunctions_numerov_coulomb_first_order.append(ground_state_wavefunction_numerov_first_order)

    # Sanity check for the energies of the first 5 energy levels for both methods
    print(f"K={K}:")
    print("Theoretical energies:", [-0.5 / n**2 for n in range(1, 6)]) 
    print("Finite Differencing Method Energies:", energies_fd[:5]) # Print the first 5 energy levels
    print("Numerov Method Zero Order Energies:", energies_numerov_zero_order[:5]) # Print the first 5 energy levels
    print("Numerov Method First Order Energies:", energies_numerov_first_order[:5]) # Print the first 5 energy levels
    print()

# %%
# Plotting the ground state wavefunctions for both methods and comparing them to the theoretical wavefunction of the hydrogen atom.

colors = plt.cm.rainbow(np.linspace(0, 1, len(K_values)))

plt.figure(figsize=(12, 6))
for i, K in enumerate(K_values):
    r = np.linspace(0, R, K+1)
    plt.plot(r, ground_state_wavefunctions_fd_coulomb[i], label=f'Finite Differencing K={K}', linestyle='dotted', color=colors[i])
    plt.plot(r, ground_state_wavefunctions_numerov_coulomb_zero_order[i], label=f'Numerov K={K}', linestyle='dashed', color=colors[i])
    plt.plot(r, ground_state_wavefunctions_numerov_coulomb_first_order[i], label=f'Numerov First Order K={K}', linestyle='dashdot', color=colors[i])

# Theoretical wavefunction for the hydrogen atom (l=0, n=0)
r = np.linspace(0, R, 1000)
u_theoretical = 2 * np.exp(-r) * r
plt.plot(r, u_theoretical, label='Theoretical', linestyle='solid', color = 'black')

plt.xlabel('r')
plt.ylabel('Wavefunction')
plt.title('Ground State Wavefunctions of the Hydrogen Atom')
plt.legend(loc='upper right')
plt.show()

# %%
# Creating a table to compare the ground state energies obtained from both methods with the theoretical value, and calculating the residual error for each method in log-log plot.

import pandas as pd
data = {
    'K': K_values,
    'Ground State Energy (Finite Differencing)': ground_state_energies_fd_coulomb,
    'Ground State Energy (Numerov Zero Order)': ground_state_energies_numerov_coulomb_zero_order,
    'Ground State Energy (Numerov First Order)': ground_state_energies_numerov_coulomb_first_order,
    'Residual Error (Finite Differencing)': [abs(energy - ground_state_theoretical_coulomb) for energy in ground_state_energies_fd_coulomb],
    'Residual Error (Numerov Zero Order)': [abs(energy - ground_state_theoretical_coulomb) for energy in ground_state_energies_numerov_coulomb_zero_order],
    'Residual Error (Numerov First Order)': [abs(energy - ground_state_theoretical_coulomb) for energy in ground_state_energies_numerov_coulomb_first_order]
}

# printing the table
df = pd.DataFrame(data)
print(df.to_string(index=False))

# fitting the residual error to a power law to find the convergence rate for both methods
# We can use a trick - we can fit a linear model to the log-log data.

K_values_log = np.log(df['K'])
numerov_residuals_zero_order = df['Residual Error (Numerov Zero Order)']
numerov_residuals_first_order = df['Residual Error (Numerov First Order)']
fd_residuals = df['Residual Error (Finite Differencing)']
log_K = np.log(df['K'])
log_numerov_residuals_zero_order = np.log(numerov_residuals_zero_order)
log_numerov_residuals_first_order = np.log(numerov_residuals_first_order)
log_fd_residuals = np.log(fd_residuals)


numerov_slope_zero_order, numerov_intercept_zero_order = np.polyfit(log_K, log_numerov_residuals_zero_order, 1)
numerov_slope_first_order, numerov_intercept_first_order = np.polyfit(log_K, log_numerov_residuals_first_order, 1)
fd_slope, fd_intercept = np.polyfit(log_K, log_fd_residuals, 1)
print("*" * 50)
print("Convergence Rates:")
print(f"Convergence rate for Numerov Zero Order method: {numerov_slope_zero_order:.2f}")
print(f"Convergence rate for Numerov First Order method: {numerov_slope_first_order:.2f}")
print(f"Convergence rate for Finite Differencing method: {fd_slope:.2f}")


# plotting the linear fit to the log-log data to show the convergence rate for both methods
plt.figure(figsize=(12, 6))
plt.scatter(K_values, numerov_residuals_zero_order, label='Numerov Zero Order Residuals', marker='x', color='blue')
plt.scatter(K_values, numerov_residuals_first_order, label='Numerov First Order Residuals', marker='x', color='green')
plt.scatter(K_values, fd_residuals, label='Finite Differencing Residuals', marker='x', color='red')
plt.plot(K_values, np.exp(numerov_intercept_zero_order) * K_values**numerov_slope_zero_order, label=f'Numerov Zero Order Fit (q={np.abs(numerov_slope_zero_order):.2f})', linestyle='dashed', color='blue')
plt.plot(K_values, np.exp(numerov_intercept_first_order) * K_values**numerov_slope_first_order, label=f'Numerov First Order Fit (q={np.abs(numerov_slope_first_order):.2f})', linestyle='dashed', color='green')
plt.plot(K_values, np.exp(fd_intercept) * K_values**fd_slope, label=f'Finite Differencing Fit (q={np.abs(fd_slope):.2f})', linestyle='dashed', color='red')
plt.xlabel('K')
plt.ylabel('Residual Error')
plt.xscale('log')
plt.yscale('log')
plt.title('Convergence Rate of Ground State Energy')
plt.legend()
plt.show()


# %% [markdown]
# # Task 4 - Second order correction to the Numerov Method

# %% [markdown]
# # Task 5 - Dependence on the Radius $R$

# %%
# calculate the first 5 energy levels for the 1st order Numerov method and compare them to the theoretical values for the hydrogen atom (E_n = -0.5 / n^2).
K = 480
R = 100
l = 0
r = np.linspace(0, R, K+1)
for n in range(1, 6):
    energies_numerov_first_order, wavefunctions_numerov_first_order = numerov_method_first_order(coulomb_potential, l=l, R=R, K=K, alpha=2)

data = {
    'n': list(range(1, 6)),
    'Energy (Numerov First Order)': energies_numerov_first_order[:5],
    'Theoretical Energy': [-0.5 / n**2 for n in range(1, 6)],
    'Residual Error': [abs(energies_numerov_first_order[i] - (-0.5 / (i+1)**2)) for i in range(5)]
}

# print the table
df = pd.DataFrame(data)
print(df.to_string(index=False))

# fit the residual error to a linear model in semi-log scale to find the convergence rate 
log_residuals = np.log(data['Residual Error'])
slope, intercept = np.polyfit(data['n'], log_residuals, 1)
print(f"Convergence rate for the first 5 energy levels: {slope:.2f}")

# Plotting the first 5 energy levels obtained from the 1st order Numerov method and comparing them to the theoretical values for the hydrogen atom.
plt.figure(figsize=(12, 6))
n_values = np.array(data['n'])
plt.scatter(n_values, data['Residual Error'], label='Residual Error', marker='x', color='blue')
plt.plot(n_values, np.exp(intercept) * np.exp(slope * n_values), label=f'Fit (q={np.abs(slope):.2f})', linestyle='dashed', color='blue')
plt.xlabel('n')
plt.ylabel('Energy')
plt.yscale('log')
plt.title('Energy Levels of the Hydrogen Atom')
plt.legend()
plt.grid()
plt.show()


# %% [markdown]
# ## Results Analysis
# The linear fit in semi-log plot shows that the functional form of the residual errors is:
# \begin{equation}
#     \eta(n) = \left|\epsilon_n + \frac{1}{2n^2}\right| = Ce^{-qn}
# \end{equation}

# %% [markdown]
# # Solving Schrodinger for atoms with many electrons
# # Add Explanations

# %%
# This helper method receives an integer Z and returns a table of (n, l, occ) so that the sum over the occ (stands for occupation) dimensions gives Z. It will be used to calculate the electron configuration of an atom with atomic number Z, by filling the orbitals according to the Aufbau principle, Hund's rule, and the Pauli exclusion principle.

def get_electron_configuration(Z):
    """
    Returns the electron configuration for an atom with atomic number Z.
    
    Parameters:
    Z : int
        The atomic number of the atom.
    
    Returns:
    config : list of tuples
        A list of tuples (n, l, occ) where n is the principal quantum number, l is the angular momentum quantum number, and occ is the occupation number of that orbital.
    """
    accumulated_electrons = 0 # denoted by 'a' in the instructions, I prefered this name for clarity.
    config = []
    n = 1
    l = 0
    while accumulated_electrons < Z:
        while l <= n - 1:
            if accumulated_electrons >= Z:
                break
            # Calculate the maximum occupation for this orbital (2(2l+1) due to s and m quantum numbers, and the Pauli exclusion principle)
            max_occ = 2 * (2 * l + 1)
            occ = min(max_occ, Z - accumulated_electrons) # Occupy as many electrons as possible in this orbital without exceeding Z
            config.append((n, l, occ))
            accumulated_electrons += occ
            l += 1
        n += 1
        l = 0
    return config

# Example usage:
Z = 18 # Argon
electron_configuration = get_electron_configuration(Z)
print(f"Electron configuration for Z={Z}:")
for n, l, occ in electron_configuration:
    print(f"n={n}, l={l}, occ={occ}")

# compare to the known electron configuration of argon, which is 1s2 2s2 2p6 3s2 3p6. This corresponds to:
# n=1, l=0, occ=2, acumulated electrons = 2
# n=2, l=0, occ=2, acumulated electrons = 4
# n=2, l=1, occ=6, acumulated electrons = 10
# n=3, l=0, occ=2. acumulated electrons = 12
# n=3, l=1, occ=6, acumulated electrons = 18

# %%
def get_relevant_orbitals_for_configuration(Z: int, V_ee: callable, R: float, K: int):
    """
    Returns the exact orbital configuration (n, l, occ) for an atom with atomic number Z, and calculates the corresponding wavefunctions and energies for each orbital using the Numerov method, taking into account the effective electron-electron interaction potential V_ee.
    
    Parameters:
    Z : int
        The atomic number of the atom.
    R : float
        The maximum radius to consider for the wavefunctions.
    K : int
        The number of grid points for the numerical methods.
    V_ee : callable
        A function that takes the electron configuration and returns the effective electron-electron interaction potential to be used in the Schrödinger equation.
    
    Returns:
    orbital_configuration : list of tuples
        A numpy array of tuples (n, l, energy, wavefunction, degeneracy) of all the relevant orbitals for the atom, sorted by energy.
    """
    l_max = np.ceil(np.sqrt(Z)) # A common approximation for the maximum angular momentum quantum number to consider, based on the atomic number Z.
    orbital_configuration = []
    for l in range(int(l_max) + 1):
        print(f"Calculating wavefunctions and energies for l={l}...")
        # using the first-order correction of the Numerov method with alpha = 2 and the given l
        energies, wavefunctions = numerov_method_first_order(lambda r: V_ee(r, l), l=l, R=R, K=K, alpha=2)
        degeneracy = 2 * (2 * l + 1) 
        
        # keeping only wavefunctions with negative energies, which correspond to bound states
        bound_indices = np.where(energies < 0)[0]
        energies = energies[bound_indices]
        wavefunctions = wavefunctions[bound_indices]

        # assigning the wavefunctions and energies to the corresponding orbitals in the electron configuration
        # The quantum number n is determined by the node counting of each of the wavefunctions, which can be done by counting the number of times the wavefunction crosses zero (excluding the boundaries at r=0 and r=R). 
        
        for i in range(wavefunctions.shape[1]):
            wavefunction = wavefunctions[:, i]
            energy = energies[i]
            nodes = np.sum(np.diff(np.sign(wavefunction)) != 0) # counting the number of nodes to determine n
            n = nodes + l + 1 # n is equal to the number of nodes plus l plus 1
            state = (n, l, energy, wavefunction, degeneracy)
            # add to the stack of orbitals
            orbital_configuration.append(state)
            print(f"Orbital (n={n}, l={l}): Energy = {energy:.6f}")
    # Now we have the orbital configuration with the energies and wavefunctions for each orbital. We need to assign the occupation numbers according to the energy levels and the degeneracy of each orbital.

    # Convert the list of tuples to a structured numpy array for easier manipulation
    orbital_configuration = np.array(orbital_configuration, dtype=[('n', int), ('l', int), ('energy', float), ('wavefunction', object), ('degeneracy', int)])
    # Sort the orbital configuration by energy
    orbital_configuration = np.sort(orbital_configuration, order='energy')
    return orbital_configuration

def get_orbitals_by_Z(orbital_configuration: np.ndarray, Z: int):
    """
    Given the orbital configuration with energies and wavefunctions for each orbital, and the atomic number Z, returns the occupied orbitals according to the Aufbau principle, Hund's rule, and the Pauli exclusion principle.
    
    Parameters:
    orbital_configuration : numpy array of tuples
        A numpy array of tuples (n, l, energy, wavefunction, degeneracy) of all the relevant orbitals for the atom, sorted by energy.
    Z : int
        The atomic number of the atom.
    
    Returns:
    occupied_orbitals : list of tuples
        A list of tuples (n, l, energy, wavefunction) for the occupied orbitals according to the electron configuration rules.
    """
    occupied_orbitals = []
    accumulated_electrons = 0
    for orbital in orbital_configuration: # iterating through the orbitals in order of increasing energy
        n, l, energy, wavefunction, degeneracy = orbital
        if accumulated_electrons >= Z:
            break
        max_occ = degeneracy # maximum occupation for this orbital
        occ = min(max_occ, Z - accumulated_electrons) # Occupy as many electrons as possible in this orbital without exceeding Z
        if occ > 0:
            occupied_orbitals.append((n, l, energy, wavefunction, occ))
            accumulated_electrons += occ
    return occupied_orbitals

# %% [markdown]
# ### and the final method is...

# %%
def get_electron_configuration_with_wavefunctions(Z: int, V_ee: callable, R: float, K: int):
    """
    Combines the previous two functions to return the electron configuration with wavefunctions for an atom with atomic number Z, taking into account the effective electron-electron interaction potential V_ee.
    
    Parameters:
    Z : int
        The atomic number of the atom.
    R : float
        The maximum radius to consider for the wavefunctions.
    K : int
        The number of grid points for the numerical methods.
    V_ee : callable
        A function that takes the electron configuration and returns the effective electron-electron interaction potential to be used in the Schrödinger equation.
    
    Returns:
    occupied_orbitals : list of tuples
        A list of tuples (n, l, energy, wavefunction) for the occupied orbitals according to the electron configuration rules.
    """
    orbital_configuration = get_relevant_orbitals_for_configuration(Z, V_ee, R, K)
    occupied_orbitals = get_orbitals_by_Z(orbital_configuration, Z)
    return occupied_orbitals

# %%
def get_electron_density(occupied_orbitals: list, r: np.ndarray):
    """
    Given the occupied orbitals with their wavefunctions and occupation numbers, calculates the electron density as a function of radius r.
    
    Parameters:
    occupied_orbitals : list of tuples
        A list of tuples (n, l, energy, wavefunction, occ) for the occupied orbitals according to the electron configuration rules.
    r : numpy array
        The radial grid points at which to calculate the electron density.
    
    Returns:
    density : numpy array
        The electron density as a function of radius r.
    """
    density = np.zeros_like(r)
    for orbital in occupied_orbitals:
        n, l, energy, wavefunction, occ = orbital
        # The contribution of each orbital to the electron density is given by occ * |u_{nl}(r) / r|^2, where u_{nl}(r) is the radial part of the wavefunction multiplied by r - which is what we have stored in the wavefunction variable.
        radial_density = occ * (wavefunction / r)**2 * (2 * l + 1) / (4 * np.pi)
        density += radial_density
    return density

def get_electron_interaction_potential(density: np.ndarray, r: np.ndarray):
    """
    Given the electron density as a function of radius r, calculates the effective electron-electron interaction potential V_ee(r) using the Poisson equation.
    
    Parameters:
    density : numpy array
        The electron density as a function of radius r.
    r : numpy array
        The radial grid points at which the density is defined.
    Returns:
    V_ee : numpy array
        The effective electron-electron interaction potential as a function of radius r.
    """
    V_ee = np.zeros_like(r)
    for i in range(len(r)):
        # use the multipole expansion to calculate the potential at radius r[i] due to the electron densityץ
        # In spherical symmetry, the 3D integral for the Culomb potential can be somplified by taking the monopole term of l=0 which gives the following expression for the potential at radius r:
        # V_ee(r) = 4 * pi * (1/r) * integral from 0 to r of (density(r') * r'^2 dr') + 4 * pi * integral from r to infinity of (density(r') * r' dr') - I've achieved this understanding with the help of Chat GPT.
        # In addition, we can approximate the integral from r to infinity by integrating up to R, since the
        # density should be negligible beyond R.
        integral_inside = np.trapz(density[:i+1] * r[:i+1]**2, r[:i+1])
        integral_outside = np.trapz(density[i:] * r[i:], r[i:])
        V_ee[i] = 4 * np.pi * (integral_inside / r[i] + integral_outside)
    return V_ee

def create_extrapolated_function_from_array(V_ee: np.ndarray, r: np.ndarray):
    """
    Given an array of potential values V_ee defined at radial grid points r, creates an extrapolated function that can be evaluated at any radius.
    
    Parameters:
    V_ee : numpy array
        The potential values defined at the radial grid points r.
    r : numpy array
        The radial grid points at which V_ee is defined.
    
    Returns:
    V_ee_function : callable
        A function that takes a radius as input and returns the corresponding potential value, extrapolating if necessary.
    """
    def V_ee_function(radius):
        if radius < r[0]:
            # Extrapolate for r < r[0] using the value at r[0]
            return V_ee[0]
        elif radius > r[-1]:
            # Extrapolate for r > r[-1] using the value at r[-1]
            return V_ee[-1]
        else:
            # Interpolate for r within the range of r
            return np.interp(radius, r, V_ee)
    return V_ee_function

# %%
def get_spectrum_and_wavefunctions_for_element_by_Z(Z: int, R: float, K: int):
    """
    Given the atomic number Z, calculates the energy spectrum and wavefunctions for the occupied orbitals of the corresponding element, taking into account the effective electron-electron interaction potential.
    
    Parameters:
    Z : int
        The atomic number of the element.
    R : float
        The maximum radius to consider for the wavefunctions.
    K : int
        The number of grid points for the numerical methods.
    
    Returns:
    occupied_orbitals : list of tuples
        A list of tuples (n, l, energy, wavefunction) for the occupied orbitals according to the electron configuration rules.
    """
    r = np.linspace(0, R, K+1)
    V_ee = np.zeros_like(r) # Initial guess for the electron-electron interaction potential.

    # iterating until convergence of the potential and the electron configuration
    while True:
        V_ee_function = create_extrapolated_function_from_array(V_ee, r) # Create a function from the initial potential array.
        occupied_orbitals = get_electron_configuration_with_wavefunctions(Z, V_ee_function, R, K)

        # calculate the electron density from the occupied orbitals.
        density = get_electron_density(occupied_orbitals, r)
        V_ee_new = get_electron_interaction_potential(density, r) # Calculate the new electron-electron interaction potential from the density.
        V_ee_new_stable = 1/2 * (V_ee + Z / (Z+1) * V_ee_new)

        # updating the potential for the next iteration
        V_ee = V_ee_new_stable

        # Check for convergence 
        if np.linalg.norm(V_ee_new_stable - V_ee) < 1e-6: # Convergence criterion based on the change in the potential.
            print("Convergence achieved.")
            break
    return occupied_orbitals

# %%
# Using the routine to calculate the spectrum and wavefunctions for Helium (Z=2). 
Z = 2
R = 20
K = 500
occupied_orbitals_helium = get_spectrum_and_wavefunctions_for_element_by_Z(Z, R, K)
print(f"Occupied orbitals for Helium (Z={Z}):")
for n, l, energy, wavefunction, occ in occupied_orbitals_helium:
    print(f"n={n}, l={l}, energy={energy:.6f}, occupation={occ}")

# %% [markdown]
# Tasks
# 1. Go over all the explanations.
# 2. Add R^2 to all linear fits.


