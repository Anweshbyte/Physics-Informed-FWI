
# 2D P-SV Elastic Wave Propagation - 4th Order Staggered Grid Implementation
# Based on Virieux (1986) staggered grid formulation
# 
# This implementation solves the 2D elastic wave equation using:
# - 4th order spatial finite differences 
# - 2nd order temporal finite differences
# - Staggered grid layout for velocity-stress formulation

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional
import time

class ElasticWave2D:
    """
    2D P-SV elastic wave propagation using 4th order staggered finite differences

    Based on:
    - Virieux, J. (1986). P-SV wave propagation in heterogeneous media: 
      Velocity-stress finite-difference method. Geophysics, 51(4), 889-901.
    - Levander, A. R. (1988). Fourth-order finite-difference P-SV seismograms. 
      Geophysics, 53(11), 1425-1436.
    """

    def __init__(self, nx: int, nz: int, dx: float, dz: float, dt: float):
        """
        Initialize 2D elastic wave solver

        Parameters:
        -----------
        nx, nz : int
            Grid dimensions (including boundary layers)
        dx, dz : float  
            Spatial grid spacing [m]
        dt : float
            Time step [s]
        """
        self.nx, self.nz = nx, nz
        self.dx, self.dz = dx, dz
        self.dt = dt

        # 4th order finite difference coefficients
        self.c1 = 9.0/8.0
        self.c2 = -1.0/24.0

        # Grid offsets for staggered grid (Virieux layout)
        self.iorder = 4  # 4th order
        self.ioXx = self.iorder // 2      # Vx x-offset
        self.ioXz = self.ioXx - 1         # Vx z-offset  
        self.ioZz = self.iorder // 2      # Vz z-offset
        self.ioZx = self.ioZz - 1         # Vz x-offset
        self.ioPx = self.iorder // 2 - 1  # stress x-offset
        self.ioPz = self.ioPx             # stress z-offset
        self.ioTx = self.iorder // 2      # Txz x-offset
        self.ioTz = self.ioTx             # Txz z-offset

        # Initialize wavefields
        self._initialize_wavefields()

    def _initialize_wavefields(self):
        """Initialize velocity and stress wavefields"""
        # Velocity components
        self.vx = np.zeros((self.nx, self.nz), dtype=np.float64)
        self.vz = np.zeros((self.nx, self.nz), dtype=np.float64)

        # Stress components  
        self.txx = np.zeros((self.nx, self.nz), dtype=np.float64)
        self.tzz = np.zeros((self.nx, self.nz), dtype=np.float64)
        self.txz = np.zeros((self.nx, self.nz), dtype=np.float64)

        # Medium parameters (will be set later)
        self.rho = None   # Density
        self.cp = None    # P-wave velocity
        self.cs = None    # S-wave velocity

        # Effective parameters for staggered grid
        self.rho_x = None  # Density at Vx positions
        self.rho_z = None  # Density at Vz positions  
        self.l2m = None    # λ + 2μ at stress positions
        self.lam = None    # λ at stress positions
        self.mu = None     # μ at shear stress positions

    def set_medium_parameters(self, rho: np.ndarray, cp: np.ndarray, cs: np.ndarray):
        """
        Set medium parameters and compute effective parameters for staggered grid

        Parameters:
        -----------
        rho : np.ndarray
            Density [kg/m³]
        cp : np.ndarray  
            P-wave velocity [m/s]
        cs : np.ndarray
            S-wave velocity [m/s]
        """
        self.rho = rho.copy()
        self.cp = cp.copy() 
        self.cs = cs.copy()

        # Compute Lamé parameters
        mu = rho * cs**2
        lam = rho * cp**2 - 2*mu
        l2m = lam + 2*mu

        # Compute effective parameters at staggered positions
        # Following Virieux (1986) averaging scheme

        # Density at velocity positions (arithmetic average)
        self.rho_x = np.zeros_like(rho)
        self.rho_z = np.zeros_like(rho)

        self.rho_x[1:, :] = 0.5 * (rho[:-1, :] + rho[1:, :])
        self.rho_z[:, 1:] = 0.5 * (rho[:, :-1] + rho[:, 1:])

        # Handle boundaries
        self.rho_x[0, :] = rho[0, :]
        self.rho_z[:, 0] = rho[:, 0]

        # Lamé parameters at stress positions
        self.l2m = l2m.copy()
        self.lam = lam.copy()

        # Shear modulus at shear stress positions (harmonic average)
        self.mu = np.zeros_like(mu)
        self.mu[1:, 1:] = 4.0 / (1.0/mu[:-1, :-1] + 1.0/mu[1:, :-1] + 
                                1.0/mu[:-1, 1:] + 1.0/mu[1:, 1:])

        # Handle boundaries for mu
        self.mu[0, :] = mu[0, :]
        self.mu[:, 0] = mu[:, 0]

        print(f"Medium parameters set:")
        print(f"  Density range: {rho.min():.0f} - {rho.max():.0f} kg/m³")
        print(f"  P-velocity range: {cp.min():.0f} - {cp.max():.0f} m/s")
        print(f"  S-velocity range: {cs.min():.0f} - {cs.max():.0f} m/s")

    def check_stability(self) -> bool:
        """
        Check CFL stability condition for 4th order scheme

        Returns:
        --------
        bool : True if stable
        """
        if self.cp is None:
            raise ValueError("Medium parameters not set")

        # CFL number for 4th order scheme (Levander 1988)
        cfl_limit = 6.0 / (7.0 * np.sqrt(3))  # ≈ 0.606

        vmax = self.cp.max()
        dx_min = min(self.dx, self.dz)

        cfl_actual = vmax * self.dt / dx_min
        stable = cfl_actual <= cfl_limit

        print(f"Stability check:")
        print(f"  CFL limit: {cfl_limit:.3f}")
        print(f"  CFL actual: {cfl_actual:.3f}")
        print(f"  Stable: {stable}")

        if not stable:
            dt_stable = cfl_limit * dx_min / vmax
            print(f"  Suggested dt: {dt_stable:.2e} s")

        return stable

    def check_dispersion(self, fmax: float) -> bool:
        """
        Check dispersion condition (grid points per wavelength)

        Parameters:
        -----------
        fmax : float
            Maximum frequency [Hz]

        Returns:
        --------
        bool : True if dispersion is acceptable
        """
        if self.cs is None:
            raise ValueError("Medium parameters not set")

        # Use S-wave (slower) for dispersion check
        vmin = self.cs.min()
        lambda_min = vmin / fmax
        dx_max = max(self.dx, self.dz)

        points_per_wavelength = lambda_min / dx_max
        acceptable = points_per_wavelength >= 5.0  # Rule of thumb

        print(f"Dispersion check:")
        print(f"  Min wavelength: {lambda_min:.1f} m")
        print(f"  Points per wavelength: {points_per_wavelength:.1f}")
        print(f"  Acceptable: {acceptable}")

        return acceptable

    def apply_source(self, ix: int, iz: int, src_type: str, amplitude: float):
        """
        Apply source at given position

        Parameters:
        -----------
        ix, iz : int
            Source position indices
        src_type : str
            Source type: 'P', 'Fx', 'Fz', 'Mxx', 'Mzz', 'Mxz'
        amplitude : float
            Source amplitude
        """
        if src_type == 'P':
            # Pressure source (explosive)
            if 0 <= ix < self.nx and 0 <= iz < self.nz:
                self.txx[ix, iz] += amplitude
                self.tzz[ix, iz] += amplitude

        elif src_type == 'Fx':
            # Force in x-direction
            if 1 <= ix < self.nx-1 and 0 <= iz < self.nz:
                self.vx[ix, iz] += amplitude / self.rho_x[ix, iz]

        elif src_type == 'Fz':
            # Force in z-direction  
            if 0 <= ix < self.nx and 1 <= iz < self.nz-1:
                self.vz[ix, iz] += amplitude / self.rho_z[ix, iz]

        elif src_type == 'Mxx':
            # Moment tensor Mxx component
            if 0 <= ix < self.nx and 0 <= iz < self.nz:
                self.txx[ix, iz] += amplitude

        elif src_type == 'Mzz':
            # Moment tensor Mzz component
            if 0 <= ix < self.nx and 0 <= iz < self.nz:
                self.tzz[ix, iz] += amplitude

        elif src_type == 'Mxz':
            # Moment tensor Mxz component
            if 1 <= ix < self.nx and 1 <= iz < self.nz:
                self.txz[ix, iz] += amplitude

    def update_velocity(self):
        """Update velocity components using 4th order finite differences"""
        # Update Vx
        for ix in range(self.ioXx, self.nx):
            for iz in range(self.ioXz, self.nz):
                if ix < self.nx-1 and iz < self.nz-1:
                    # dσxx/dx + dσxz/dz
                    dtxx_dx = (self.c1 * (self.txx[ix, iz] - self.txx[ix-1, iz]) +
                              self.c2 * (self.txx[ix+1, iz] - self.txx[ix-2, iz]))

                    dtxz_dz = (self.c1 * (self.txz[ix, iz+1] - self.txz[ix, iz]) +
                              self.c2 * (self.txz[ix, iz+2] - self.txz[ix, iz-1]))

                    self.vx[ix, iz] -= (self.dt / self.rho_x[ix, iz]) * (
                        dtxx_dx / self.dx + dtxz_dz / self.dz)

        # Update Vz  
        for ix in range(self.ioZx, self.nx):
            for iz in range(self.ioZz, self.nz):
                if ix < self.nx-1 and iz < self.nz-1:
                    # dσxz/dx + dσzz/dz
                    dtxz_dx = (self.c1 * (self.txz[ix+1, iz] - self.txz[ix, iz]) +
                              self.c2 * (self.txz[ix+2, iz] - self.txz[ix-1, iz]))

                    dtzz_dz = (self.c1 * (self.tzz[ix, iz] - self.tzz[ix, iz-1]) +
                              self.c2 * (self.tzz[ix, iz+1] - self.tzz[ix, iz-2]))

                    self.vz[ix, iz] -= (self.dt / self.rho_z[ix, iz]) * (
                        dtxz_dx / self.dx + dtzz_dz / self.dz)

    def update_stress(self):
        """Update stress components using 4th order finite differences"""
        # Update Txx and Tzz
        for ix in range(self.ioPx, self.nx):
            for iz in range(self.ioPz, self.nz):
                if ix < self.nx-2 and iz < self.nz-2:
                    # dvx/dx and dvz/dz
                    dvx_dx = (self.c1 * (self.vx[ix+1, iz] - self.vx[ix, iz]) +
                             self.c2 * (self.vx[ix+2, iz] - self.vx[ix-1, iz]))

                    dvz_dz = (self.c1 * (self.vz[ix, iz+1] - self.vz[ix, iz]) +
                             self.c2 * (self.vz[ix, iz+2] - self.vz[ix, iz-1]))

                    self.txx[ix, iz] -= self.dt * (
                        self.l2m[ix, iz] * dvx_dx / self.dx +
                        self.lam[ix, iz] * dvz_dz / self.dz)

                    self.tzz[ix, iz] -= self.dt * (
                        self.l2m[ix, iz] * dvz_dz / self.dz +
                        self.lam[ix, iz] * dvx_dx / self.dx)

        # Update Txz
        for ix in range(self.ioTx, self.nx):
            for iz in range(self.ioTz, self.nz):
                if ix < self.nx-1 and iz < self.nz-1:
                    # dvx/dz + dvz/dx
                    dvx_dz = (self.c1 * (self.vx[ix, iz] - self.vx[ix, iz-1]) +
                             self.c2 * (self.vx[ix, iz+1] - self.vx[ix, iz-2]))

                    dvz_dx = (self.c1 * (self.vz[ix, iz] - self.vz[ix-1, iz]) +
                             self.c2 * (self.vz[ix+1, iz] - self.vz[ix-2, iz]))

                    self.txz[ix, iz] -= self.dt * self.mu[ix, iz] * (
                        dvx_dz / self.dz + dvz_dx / self.dx)

    def apply_absorbing_boundary(self, npml: int = 20):
        """
        Apply simple absorbing boundary conditions (tapering)

        Parameters:
        -----------
        npml : int
            Number of points for boundary layer
        """
        if npml <= 0:
            return

        # Create tapering weights
        taper = np.ones((self.nx, self.nz))

        for i in range(npml):
            weight = np.exp(-((npml - i) / (0.3 * npml))**2)

            # Left and right boundaries
            taper[i, :] *= weight
            taper[-(i+1), :] *= weight

            # Top and bottom boundaries  
            taper[:, i] *= weight
            taper[:, -(i+1)] *= weight

        # Apply tapering to all wavefields
        self.vx *= taper
        self.vz *= taper
        self.txx *= taper
        self.tzz *= taper
        self.txz *= taper

    def time_step(self):
        """Perform one time step of the simulation"""
        self.update_velocity()
        self.update_stress()

    def simulate(self, nt: int, src_ix: int, src_iz: int, src_type: str, 
                wavelet: np.ndarray, rec_ix: Optional[np.ndarray] = None, 
                rec_iz: Optional[np.ndarray] = None, snapshot_interval: int = 0) -> dict:
        """
        Run full simulation

        Parameters:
        -----------
        nt : int
            Number of time steps
        src_ix, src_iz : int
            Source position
        src_type : str
            Source type
        wavelet : np.ndarray
            Source time function
        rec_ix, rec_iz : np.ndarray, optional
            Receiver positions
        snapshot_interval : int
            Interval for saving snapshots (0 = no snapshots)

        Returns:
        --------
        dict : Simulation results
        """
        print(f"Starting simulation:")
        print(f"  Time steps: {nt}")
        print(f"  Source at: ({src_ix}, {src_iz})")
        print(f"  Source type: {src_type}")

        # Initialize results
        results = {}

        # Receiver arrays
        if rec_ix is not None and rec_iz is not None:
            nrec = len(rec_ix)
            results['vx_rec'] = np.zeros((nt, nrec))
            results['vz_rec'] = np.zeros((nt, nrec))
            results['txx_rec'] = np.zeros((nt, nrec))
            results['tzz_rec'] = np.zeros((nt, nrec))
            results['rec_ix'] = rec_ix
            results['rec_iz'] = rec_iz

        # Snapshots
        snapshots = []
        snapshot_times = []

        # Time stepping
        start_time = time.time()
        for it in range(nt):
            # Apply source
            if it < len(wavelet):
                self.apply_source(src_ix, src_iz, src_type, wavelet[it])

            # Update wavefields
            self.time_step()

            # Apply boundary conditions
            self.apply_absorbing_boundary()

            # Record at receivers
            if rec_ix is not None:
                for irec in range(nrec):
                    ix, iz = rec_ix[irec], rec_iz[irec]
                    if 0 <= ix < self.nx and 0 <= iz < self.nz:
                        results['vx_rec'][it, irec] = self.vx[ix, iz]
                        results['vz_rec'][it, irec] = self.vz[ix, iz]
                        results['txx_rec'][it, irec] = self.txx[ix, iz]
                        results['tzz_rec'][it, irec] = self.tzz[ix, iz]

            # Save snapshots
            if snapshot_interval > 0 and it % snapshot_interval == 0:
                snapshot = {
                    'vx': self.vx.copy(),
                    'vz': self.vz.copy(), 
                    'txx': self.txx.copy(),
                    'tzz': self.tzz.copy(),
                    'txz': self.txz.copy()
                }
                snapshots.append(snapshot)
                snapshot_times.append(it * self.dt)

            # Progress update
            if (it + 1) % (nt // 10) == 0:
                progress = (it + 1) / nt * 100
                elapsed = time.time() - start_time
                eta = elapsed / (it + 1) * (nt - it - 1)
                print(f"  Progress: {progress:.0f}% (ETA: {eta:.1f}s)")

        print(f"Simulation completed in {time.time() - start_time:.1f}s")

        # Store snapshots
        if snapshots:
            results['snapshots'] = snapshots
            results['snapshot_times'] = snapshot_times

        return results


def create_ricker_wavelet(nt: int, dt: float, f0: float, t0: Optional[float] = None) -> np.ndarray:
    """
    Create Ricker wavelet

    Parameters:
    -----------
    nt : int
        Number of time samples
    dt : float
        Time sampling [s]
    f0 : float
        Peak frequency [Hz]
    t0 : float, optional
        Time shift [s]. If None, centers the wavelet

    Returns:
    --------
    np.ndarray : Ricker wavelet
    """
    if t0 is None:
        t0 = 2.0 / f0  # Center the wavelet

    t = np.arange(nt) * dt - t0
    a = (np.pi * f0 * t) ** 2
    ricker = (1 - 2*a) * np.exp(-a)

    return ricker


def create_homogeneous_model(nx: int, nz: int, rho: float, cp: float, cs: float) -> tuple:
    """
    Create homogeneous medium model

    Parameters:
    -----------
    nx, nz : int
        Model dimensions
    rho : float
        Density [kg/m³]
    cp : float  
        P-wave velocity [m/s]
    cs : float
        S-wave velocity [m/s]

    Returns:
    --------
    tuple : (rho_model, cp_model, cs_model)
    """
    rho_model = np.full((nx, nz), rho)
    cp_model = np.full((nx, nz), cp)  
    cs_model = np.full((nx, nz), cs)

    return rho_model, cp_model, cs_model


# Example usage demonstration
def run_example():
    """Run a simple example simulation"""
    print("=== 2D P-SV Elastic Wave Example ===\n")

    # Model parameters
    nx, nz = 201, 101
    dx, dz = 5.0, 5.0  # 5m grid spacing
    dt = 0.0005  # 0.5ms time step

    # Medium parameters (homogeneous)
    rho = 2000.0  # kg/m³
    cp = 3000.0   # m/s
    cs = 1500.0   # m/s

    # Create model
    rho_model, cp_model, cs_model = create_homogeneous_model(nx, nz, rho, cp, cs)

    # Initialize solver
    solver = ElasticWave2D(nx, nz, dx, dz, dt)
    solver.set_medium_parameters(rho_model, cp_model, cs_model)

    # Check stability and dispersion
    f0 = 25.0  # 25 Hz source
    stable = solver.check_stability()
    dispersive = solver.check_dispersion(f0)

    if not stable:
        print("Warning: Simulation may be unstable!")

    # Create source wavelet
    nt = 1000
    wavelet = create_ricker_wavelet(nt, dt, f0)

    # Source and receiver setup
    src_ix, src_iz = nx//2, nz//2  # Center source

    # Line of receivers
    nrec = 21
    rec_ix = np.full(nrec, nx//2)
    rec_iz = np.linspace(10, nz-10, nrec, dtype=int)

    print(f"\nRunning simulation...")

    # Run simulation
    results = solver.simulate(nt, src_ix, src_iz, 'P', wavelet, 
                            rec_ix, rec_iz, snapshot_interval=50)

    print(f"\nSimulation results:")
    print(f"  Receivers: {len(results['vx_rec'][0])}")
    if 'snapshots' in results:
        print(f"  Snapshots: {len(results['snapshots'])}")

    return solver, results


if __name__ == "__main__":
    solver, results = run_example()
