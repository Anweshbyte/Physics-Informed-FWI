import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from numba import njit
import time

def psv_forward_modeling():
    """
    Performs a 2D P-SV finite-difference forward modeling simulation
    with a fourth-order staggered-grid scheme and PML boundaries.
    """
    # --- Simulation Parameters ---
    nx = 1001       # Number of grid points in x-direction
    nz = 1001       # Number of grid points in z-direction
    dx = 10.0      # Grid spacing in x (m)
    dz = 10.0      # Grid spacing in z (m)
    nt = 1501      # Number of time steps
    dt = 0.001     # Time step (s)

    # --- Source Parameters ---
    f0 = 15.0      # Dominant frequency of the source wavelet (Hz)
    t0 = 1.2 / f0  # Time shift for the source
    sx = nx // 2   # Source x-position (grid point)
    sz = nz // 2   # Source z-position (grid point)

    npml = 50      # Number of PML grid points on each side
    pml_alpha = 2 * f0 # PML absorption coefficient, scales with frequency

    # --- Material Properties (Homogeneous Medium) ---
    vp = 3000.0    # P-wave velocity (m/s)
    vs = 1732.0    # S-wave velocity (m/s)
    rho = 2200.0   # Density (kg/m^3)

    # --- Stability Check (Courant Condition) ---
    max_vel = vp
    courant_num = max_vel * dt * np.sqrt(1/dx**2 + 1/dz**2)
    print(f"Courant Number: {courant_num:.4f}")
    if courant_num > 1.0:
        print("(Courant number > 1).")

    # Calculate Lamé parameters and elastic coefficients
    lam = rho * (vp**2 - 2 * vs**2)
    mu = rho * vs**2
    c11 = lam + 2 * mu
    c13 = lam
    c33 = lam + 2 * mu
    c55 = mu

    c = np.array([1.125, -0.046875]) # [9/8, -1/24]
    start_time = time.time()
    
    vz_snapshots = simulation_loop(nx, nz, dx, dz, nt, dt, c,
                                   c11, c13, c33, c55, rho,
                                   sx, sz, f0, t0, npml, pml_alpha)
                                   
    end_time = time.time()

    fig, ax = plt.subplots(figsize=(8, 8))
    vmax = np.percentile(np.abs(vz_snapshots), 99.8)
    vmin = -vmax

    im = ax.imshow(vz_snapshots[0], cmap='seismic', vmin=vmin, vmax=vmax,
                   extent=[0, nx*dx, nz*dz, 0], interpolation='spline16', aspect='auto')
    
    title = ax.set_title(f"Time: {0.0:.3f} s")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Z (m)")
    
    # Add a colorbar
    cbar = fig.colorbar(im, ax=ax, orientation='vertical', shrink=0.8)
    cbar.set_label("Vertical Velocity (m/s)")

    # Animation update function
    def update(frame):
        im.set_array(vz_snapshots[frame])
        title.set_text(f"Time: {(frame * 20 * dt):.3f} s")
        return [im, title]

    anim = FuncAnimation(fig, update, frames=len(vz_snapshots), blit=True)

    try:
        anim.save('psv_wave_propagation.gif', writer='pillow', fps=15)
    except Exception as e:
        print(f"Error saving animation: {e}")

    plt.close(fig)

@njit
def simulation_loop(nx, nz, dx, dz, nt, dt, c, c11, c13, c33, c55, rho, sx, sz, f0, t0, npml, pml_alpha):

    # --- Grid Initialization ---
    vx = np.zeros((nx, nz))
    vz = np.zeros((nx, nz))
    txx = np.zeros((nx, nz))
    tzz = np.zeros((nx, nz))
    txz = np.zeros((nx, nz))

    # --- PML Profile Setup ---
    # These arrays define the damping strength within the PML region
    pml_x = np.zeros(nx)
    pml_z = np.zeros(nz)
    for i in range(npml):
        val = pml_alpha * ((npml - i) / npml)**2
        pml_x[i] = val
        pml_x[nx - 1 - i] = val
        pml_z[i] = val
        pml_z[nz - 1 - i] = val
    
    # PML memory variables for the split-field formulation
    mvx_z = np.zeros((nx, nz))
    mvz_x = np.zeros((nx, nz))
    mtxx_x = np.zeros((nx, nz))
    mtzz_z = np.zeros((nx, nz))
    mtxz_x = np.zeros((nx, nz))
    mtxz_z = np.zeros((nx, nz))

    # --- Source Time Function (Ricker Wavelet) ---
    t = np.arange(nt) * dt
    src = (1.0 - 2.0 * (np.pi * f0 * (t - t0))**2) * np.exp(-(np.pi * f0 * (t - t0))**2)

    snapshot_interval = 20
    n_snapshots = (nt - 1) // snapshot_interval + 1
    vz_snapshots = np.zeros((n_snapshots, nz, nx))

    for it in range(nt):
        for i in range(2, nx - 2):
            for j in range(2, nz - 2):
                dvx_dx = (c[0] * (vx[i, j] - vx[i-1, j]) + c[1] * (vx[i+1, j] - vx[i-2, j])) / dx
                dvz_dz = (c[0] * (vz[i, j] - vz[i, j-1]) + c[1] * (vz[i, j+1] - vz[i, j-2])) / dz
                
                new_txx = txx[i,j] + dt * (c11 * dvx_dx + c13 * dvz_dz)
                new_tzz = tzz[i,j] + dt * (c13 * dvx_dx + c33 * dvz_dz)
                
                mtxx_x[i,j] = (1 - pml_x[i]*dt) * mtxx_x[i,j] + (c11 * dvx_dx + c13 * dvz_dz) * dt
                mtzz_z[i,j] = (1 - pml_z[j]*dt) * mtzz_z[i,j] + (c13 * dvx_dx + c33 * dvz_dz) * dt
                txx[i,j] = (1 - pml_x[i]*dt) * new_txx - pml_x[i]*dt*mtxx_x[i,j]
                tzz[i,j] = (1 - pml_z[j]*dt) * new_tzz - pml_z[j]*dt*mtzz_z[i,j]

                dvz_dx = (c[0] * (vz[i+1, j] - vz[i, j]) + c[1] * (vz[i+2, j] - vz[i-1, j])) / dx
                dvx_dz = (c[0] * (vx[i, j+1] - vx[i, j]) + c[1] * (vx[i, j+2] - vx[i, j-1])) / dz
                
                new_txz = txz[i,j] + dt * c55 * (dvz_dx + dvx_dz)
                
                mtxz_x[i,j] = (1 - pml_x[i]*dt) * mtxz_x[i,j] + c55 * (dvz_dx + dvx_dz) * dt
                mtxz_z[i,j] = (1 - pml_z[j]*dt) * mtxz_z[i,j] + c55 * (dvz_dx + dvx_dz) * dt
                txz[i,j] = (1-pml_x[i]*dt)*(1-pml_z[j]*dt)*new_txz - (pml_x[i]*dt*mtxz_x[i,j] + pml_z[j]*dt*mtxz_z[i,j])

        # --- 2. Update Velocity Fields (vx, vz) ---
        for i in range(2, nx - 2):
            for j in range(2, nz - 2):
                # Calculate spatial derivatives of stress
                dtxx_dx = (c[0] * (txx[i+1, j] - txx[i, j]) + c[1] * (txx[i+2, j] - txx[i-1, j])) / dx
                dtxz_dz = (c[0] * (txz[i, j] - txz[i, j-1]) + c[1] * (txz[i, j+1] - txz[i, j-2])) / dz
                dtzz_dz = (c[0] * (tzz[i, j+1] - tzz[i, j]) + c[1] * (tzz[i, j+2] - tzz[i, j-1])) / dz
                dtxz_dx = (c[0] * (txz[i, j] - txz[i-1, j]) + c[1] * (txz[i+1, j] - txz[i-2, j])) / dx

                # Update velocity components using the equation of motion
                new_vx = vx[i,j] + (dt / rho) * (dtxx_dx + dtxz_dz)
                new_vz = vz[i,j] + (dt / rho) * (dtxz_dx + dtzz_dz)
                
                # Apply PML damping to vx and vz
                mvx_z[i,j] = (1 - pml_z[j]*dt) * mvx_z[i,j] + (dtxx_dx + dtxz_dz) * dt / rho
                mvz_x[i,j] = (1 - pml_x[i]*dt) * mvz_x[i,j] + (dtxz_dx + dtzz_dz) * dt / rho
                vx[i,j] = (1 - pml_z[j]*dt) * new_vx - pml_z[j]*dt * mvx_z[i,j]
                vz[i,j] = (1 - pml_x[i]*dt) * new_vz - pml_x[i]*dt * mvz_x[i,j]
        
        # --- 3. Inject Source Term ---
        vz[sx, sz] += src[it] * dt / rho
        
        # --- 4. Store Snapshot for Animation ---
        if it % snapshot_interval == 0:
            snapshot_index = it // snapshot_interval
            vz_snapshots[snapshot_index, :, :] = vz.T
            
    return vz_snapshots

psv_forward_modeling()
