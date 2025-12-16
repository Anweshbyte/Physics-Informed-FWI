import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from numba import njit
import time

USE_NUMBA = True

def calculate_cpml_params(n, npml, spacing, r, n_order, alpha_max, vp, kappa_max=8.0):
    d_vals = np.zeros(n)
    k_vals = np.ones(n)   
    alpha_vals = np.zeros(n)

    d_pml = npml * spacing

    sigma_max = -(n_order + 1) * np.log(r) / (2.0 * d_pml) * vp

    denom_left = max(1, npml - 1)
    for ii in range(npml):
        dist = (npml - 1 - ii) / denom_left
        d_vals[ii] = sigma_max * (dist ** n_order)
        k_vals[ii] = 1.0 + (kappa_max - 1.0) * (dist ** n_order)
        alpha_vals[ii] = alpha_max * (1.0 - dist)  

    denom_right = max(1, npml - 1)
    for ii in range(n - npml, n):
        idx = ii - (n - npml)
        dist = idx / denom_right
        d_vals[ii] = sigma_max * (dist ** n_order)
        k_vals[ii] = 1.0 + (kappa_max - 1.0) * (dist ** n_order)
        alpha_vals[ii] = alpha_max * (1.0 - dist)

    return d_vals, k_vals, alpha_vals


def calculate_cpml_coefficients(d, k, alpha, dt):
    n = len(d)
    a = np.zeros(n)
    b = np.zeros(n)

    for i in range(n):
        if d[i] > 0:
            b[i] = np.exp(-(d[i] / k[i] + alpha[i]) * dt)
            denom = d[i] + k[i] * alpha[i]
            a[i] = (d[i] / k[i]) * (b[i] - 1.0) / denom if denom != 0 else 0.0
        else:
            b[i] = 1.0
            a[i] = 0.0

    return a, b


def psv_forward_modeling(nx=201, nz=201, dx=10.0, dz=10.0, nt=2001, dt=0.001, f0=10.0, t0=None):
    nx = 1001       # Number of grid points x
    nz = 1001       # Number of grid points z
    dx = 10.0      # Grid spacing in x 
    dz = 10.0      # Grid spacing in z 
    nt = 1501      # Number of time steps
    dt = 0.001     # Time step

    # --- Source Parameters ---
    f0 = 10.0      # Dominant frequency of the source wavelet (Hz)
    t0 = 1.2 / f0  # Time shift for the source
    sx = nx // 2   # Source x-position (grid point)
    sz = nz // 2   # Source z-position (grid point)

    npml = 50      
    cpml_r = 1e-10  
    cpml_n = 4.0   
    cpml_alpha_max = 2.0 * np.pi * f0  


    vp = 3000.0    # P-wave velocity (m/s)
    vs = 1732.0    # S-wave velocity (m/s)
    rho = 2200.0   # Density (kg/m^3)

    max_vel = vp
    courant_num = max_vel * dt * np.sqrt(1.0 / dx**2 + 1.0 / dz**2)
    print(f"Courant Number: {courant_num:.4f}")
    if courant_num > 1.0:
        print("Warning: Simulation might be unstable (Courant number > 1).")

    # Calculate Lamé parameters and elastic coefficients
    lam = rho * (vp**2 - 2 * vs**2)
    mu = rho * vs**2
    c11 = lam + 2 * mu
    c13 = lam
    c33 = lam + 2 * mu
    c55 = mu

    c = np.array([1.125, -0.046875]) # [9/8, -1/24]

    d_x, k_x, alpha_x = calculate_cpml_params(nx, npml, dx, cpml_r, cpml_n, cpml_alpha_max, vp)
    a_x, b_x = calculate_cpml_coefficients(d_x, k_x, alpha_x, dt)

    d_z, k_z, alpha_z = calculate_cpml_params(nz, npml, dz, cpml_r, cpml_n, cpml_alpha_max, vp)
    a_z, b_z = calculate_cpml_coefficients(d_z, k_z, alpha_z, dt)
    
    # --- Run the core simulation ---
    print("Starting simulation with CPML boundaries...")
    start_time = time.time()
    
    # use wrapper to allow conditional njit usage
    global simulation_loop_cpml
    vz_snapshots, rec_vz, rec_positions = simulation_loop_cpml(nx, nz, dx, dz, nt, dt, c,
                                        c11, c13, c33, c55, rho,
                                        sx, sz, f0, t0, 
                                        a_x, b_x, k_x, a_z, b_z, k_z,
                                        npml)  # pass npml if needed for introspection inside

    end_time = time.time()
    print(f"Simulation finished in {end_time - start_time:.2f} seconds.")

    try:
        vz_snapshots = vz_snapshots.astype(np.float32)
    except Exception:
        vz_snapshots = np.array(vz_snapshots, dtype=np.float32)

    # --- Analytical Verification ---
    t = np.arange(nt) * dt

    # Setup receivers: 2 receivers above the source
    nrec = 2
    rec_positions = np.zeros((nrec, 2), dtype=np.int32)
    for idx in range(nrec):
        rec_positions[idx, 0] = sx
        rec_positions[idx, 1] = sz - (idx + 1) * 25

    for m in range(nrec):
        ix, iz = rec_positions[m]
        dz_m = (iz - sz) * dz
        
        # Analytical trace (P + S)
        analytic_total, analytic_P, analytic_S = analytic_plane_PS_trace(t, dz_m, vp, vs, rho, f0, t0)
        sim_win = rec_vz[:, m]   # full time series
        ana_win = analytic_total  # full time series
        
        # --- Absolute amplitude comparison ---
        peak_sim = np.max(np.abs(sim_win))
        peak_ana = np.max(np.abs(ana_win))
        abs_amp_error = (peak_sim - peak_ana) / peak_ana * 100  # percent error
        
        # --- First arrival time ---
        tauP = abs(dz_m) / vp
        win_len = int(0.1 / dt)
        center_idx = int(tauP / dt)
        start_idx = max(center_idx - win_len//2, 0)
        end_idx = min(center_idx + win_len//2, nt)
        sim_win_local = sim_win[start_idx:end_idx]
        ana_win_local = ana_win[start_idx:end_idx]
        arrival_error = first_arrival_time(sim_win_local, t[start_idx:end_idx]) - tauP
        
        # --- Shape correlation ---
        scale = best_fit_scale(sim_win_local, ana_win_local)
        ana_win_scaled = scale * ana_win_local
        shape_corr = corr(sim_win_local, ana_win_scaled)
        
        print(f"Receiver {m}:")
        print(f"  Absolute amplitude error = {abs_amp_error:.2f} %")
        print(f"  P-arrival error = {arrival_error*1000:.2f} ms")
        print(f"  Shape correlation = {shape_corr:.6f}")

    # --- Plot numerical and analytical traces for the two receivers ---
    plt.figure(figsize=(12, 6))
    for m in range(nrec):
        ix, iz = rec_positions[m]
        dz_m = (iz - sz) * dz
        analytic_total, _, _ = analytic_plane_PS_trace(t, dz_m, vp, vs, rho, f0, t0)
        plt.subplot(nrec, 1, m+1)
        plt.plot(t, rec_vz[:, m], label='Numerical')
        plt.plot(t, analytic_total, label='Analytical', linestyle='dashed')
        plt.title(f'Receiver {m} at position (x={ix}, z={iz})')
        plt.xlabel('Time (s)')
        plt.ylabel('Vertical Velocity (m/s)')
        plt.legend()
        plt.grid(True)
    plt.tight_layout()
    plt.show()

    # --- Create and Save Animation ---
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Use a percentile to avoid extreme values from dominating the color scale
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

    snapshot_interval = 20  # same value used in simulation loop
    # Animation update function
    def update(frame):
        im.set_array(vz_snapshots[frame])
        title.set_text(f"Time: {(frame * snapshot_interval * dt):.3f} s")
        return [im, title]

    # Create the animation object
    anim = FuncAnimation(fig, update, frames=len(vz_snapshots), blit=True)

    # Save the animation as a GIF
    try:
        anim.save('psv_wave_propagation_cpml.gif', writer='pillow', fps=15)
        print("Animation saved as 'psv_wave_propagation_cpml.gif'")
    except Exception as e:
        print(f"Error saving animation: {e}")
        print("Please ensure you have 'Pillow' installed (`pip install Pillow`).")

    plt.close(fig)

    return vz_snapshots, rec_vz, rec_positions


# --- Simulation core (non-jitted version) ---
def simulation_loop_cpml_py(nx, nz, dx, dz, nt, dt, c, c11, c13, c33, c55, rho, 
                         sx, sz, f0, t0, a_x, b_x, k_x, a_z, b_z, k_z, npml):
    """
    Main simulation loop with CPML boundary conditions (pure Python version).
    Kept structurally identical to your original function but made parameter names clearer.
    """
    # --- Grid Initialization ---
    vx = np.zeros((nx, nz))
    vz = np.zeros((nx, nz))
    txx = np.zeros((nx, nz))
    tzz = np.zeros((nx, nz))
    txz = np.zeros((nx, nz))

    # --- CPML Auxiliary Variables ---
    psi_vx_x = np.zeros((nx, nz))
    psi_vx_z = np.zeros((nx, nz))
    psi_vz_x = np.zeros((nx, nz))
    psi_vz_z = np.zeros((nx, nz))
    
    psi_txx_x = np.zeros((nx, nz))
    psi_tzz_z = np.zeros((nx, nz))
    psi_txz_x = np.zeros((nx, nz))
    psi_txz_z = np.zeros((nx, nz))

    # --- Source Time Function (Ricker Wavelet) ---
    t = np.arange(nt) * dt
    src = (1.0 - 2.0 * (np.pi * f0 * (t - t0))**2) * np.exp(-(np.pi * f0 * (t - t0))**2)

    # Array to store snapshots
    snapshot_interval = 20
    n_snapshots = (nt - 1) // snapshot_interval + 1
    vz_snapshots = np.zeros((n_snapshots, nz, nx))

    nrec = 5
    rec_positions = np.zeros((nrec, 2), dtype=np.int32)
    for idx, k in enumerate(range(-2, 3)):
        rec_positions[idx, 0] = sx
        rec_positions[idx, 1] = sz + k * 25

    rec_vz = np.zeros((nt, nrec), dtype=np.float32)

    # --- Main Time-Stepping Loop ---
    for it in range(nt):
        # --- 1. Update Stress Fields with CPML ---
        for i in range(2, nx - 2):
            for j in range(2, nz - 2):
                # Calculate spatial derivatives of velocity
                dvx_dx = (c[0] * (vx[i, j] - vx[i-1, j]) + c[1] * (vx[i+1, j] - vx[i-2, j])) / dx
                dvz_dz = (c[0] * (vz[i, j] - vz[i, j-1]) + c[1] * (vz[i, j+1] - vz[i, j-2])) / dz
                
                # Update CPML auxiliary variables for normal stresses
                psi_txx_x[i, j] = b_x[i] * psi_txx_x[i, j] + a_x[i] * dvx_dx
                psi_tzz_z[i, j] = b_z[j] * psi_tzz_z[i, j] + a_z[j] * dvz_dz
                
                # Update normal stresses with CPML correction
                dvx_dx_cpml = dvx_dx / k_x[i] + psi_txx_x[i, j]
                dvz_dz_cpml = dvz_dz / k_z[j] + psi_tzz_z[i, j]
                
                txx[i, j] += dt * (c11 * dvx_dx_cpml + c13 * dvz_dz_cpml)
                tzz[i, j] += dt * (c13 * dvx_dx_cpml + c33 * dvz_dz_cpml)

                # Derivatives for shear stress (staggered grid)
                dvz_dx = (c[0] * (vz[i+1, j] - vz[i, j]) + c[1] * (vz[i+2, j] - vz[i-1, j])) / dx
                dvx_dz = (c[0] * (vx[i, j+1] - vx[i, j]) + c[1] * (vx[i, j+2] - vx[i, j-1])) / dz
                
                # Update CPML auxiliary variables for shear stress
                psi_txz_x[i, j] = b_x[i] * psi_txz_x[i, j] + a_x[i] * dvz_dx
                psi_txz_z[i, j] = b_z[j] * psi_txz_z[i, j] + a_z[j] * dvx_dz
                
                # Update shear stress with CPML correction
                dvz_dx_cpml = dvz_dx / k_x[i] + psi_txz_x[i, j]
                dvx_dz_cpml = dvx_dz / k_z[j] + psi_txz_z[i, j]
                
                txz[i, j] += dt * c55 * (dvz_dx_cpml + dvx_dz_cpml)

        # --- 2. Update Velocity Fields with CPML ---
        for i in range(2, nx - 2):
            for j in range(2, nz - 2):
                # Calculate spatial derivatives of stress
                dtxx_dx = (c[0] * (txx[i+1, j] - txx[i, j]) + c[1] * (txx[i+2, j] - txx[i-1, j])) / dx
                dtxz_dz = (c[0] * (txz[i, j] - txz[i, j-1]) + c[1] * (txz[i, j+1] - txz[i, j-2])) / dz
                dtzz_dz = (c[0] * (tzz[i, j+1] - tzz[i, j]) + c[1] * (tzz[i, j+2] - tzz[i, j-1])) / dz
                dtxz_dx = (c[0] * (txz[i, j] - txz[i-1, j]) + c[1] * (txz[i+1, j] - txz[i-2, j])) / dx

                # Update CPML auxiliary variables for velocities
                psi_vx_x[i, j] = b_x[i] * psi_vx_x[i, j] + a_x[i] * dtxx_dx
                psi_vx_z[i, j] = b_z[j] * psi_vx_z[i, j] + a_z[j] * dtxz_dz
                psi_vz_x[i, j] = b_x[i] * psi_vz_x[i, j] + a_x[i] * dtxz_dx
                psi_vz_z[i, j] = b_z[j] * psi_vz_z[i, j] + a_z[j] * dtzz_dz
                
                # Update velocities with CPML correction
                dtxx_dx_cpml = dtxx_dx / k_x[i] + psi_vx_x[i, j]
                dtxz_dz_cpml = dtxz_dz / k_z[j] + psi_vx_z[i, j]
                dtxz_dx_cpml = dtxz_dx / k_x[i] + psi_vz_x[i, j]
                dtzz_dz_cpml = dtzz_dz / k_z[j] + psi_vz_z[i, j]
                
                vx[i, j] += (dt / rho) * (dtxx_dx_cpml + dtxz_dz_cpml)
                vz[i, j] += (dt / rho) * (dtxz_dx_cpml + dtzz_dz_cpml)

        # Record receiver data
        for m in range(nrec):
            ix, iz = rec_positions[m]
            rec_vz[it, m] = vz[ix, iz]
        
        # --- 3. Inject Source Term (stress-based isotropic perturbation) ---
        for i in range(nx):
            txx[i, sz] += src[it]
            tzz[i, sz] += src[it]
        
        # --- 4. Store Snapshot for Animation ---
        if it % snapshot_interval == 0:
            snapshot_index = it // snapshot_interval
            # store transposed so later imshow(x,z) maps correctly
            vz_snapshots[snapshot_index, :, :] = vz.T
            
    return vz_snapshots, rec_vz, rec_positions


# --- Conditionally wrap with numba.jit if requested ---
if USE_NUMBA:
    try:
        simulation_loop_cpml = njit(simulation_loop_cpml_py)
    except Exception as e:
        print("Numba njit wrapper failed at definition time. Falling back to pure Python implementation.")
        print("Numba error:", e)
        simulation_loop_cpml = simulation_loop_cpml_py
else:
    simulation_loop_cpml = simulation_loop_cpml_py


def ricker(t, f0, t0):
    a = np.pi * f0 * (t - t0)
    return (1.0 - 2.0*a*a) * np.exp(-a*a)

# def analytic_plane_P_trace(t, dz_m, vp, f0, t0):
#     tau = abs(dz_m) / vp
#     return ricker(t - tau, f0, t0)

def analytic_plane_PS_trace(t, dz_m, vp, vs, rho, f0, t0):
    # Travel times
    tau_p = abs(dz_m) / vp
    tau_s = abs(dz_m) / vs

    # Ricker arrivals
    p_wave = ricker(t - tau_p, f0, t0)
    s_wave = ricker(t - tau_s, f0, t0)

    # 2D line source scaling for velocity (heuristic from Green's function in 2D)
    # Factor: 1/sqrt(distance) in 2D, scaled by density for velocity
    # dz_m in meters
    eps = 1e-8  # avoid division by zero
    # A_p = 1.0 / (rho * vp) / np.sqrt(abs(dz_m) + eps)
    # A_s = 1.0 / (rho * vs) / np.sqrt(abs(dz_m) + eps)
    A_p = 1.0 / (rho * vp)
    A_s = 1.0 / (rho * vs)

    p_vz = A_p * p_wave
    s_vz = A_s * s_wave

    total_vz = p_vz + s_vz
    return total_vz, p_vz, s_vz

def first_arrival_time(y, t, frac=0.05):
    thr = frac * np.max(np.abs(y))
    idx = np.argmax(np.abs(y) >= thr)
    return t[idx]

def best_fit_scale(y, x):
    denom = np.dot(x, x)
    return 0.0 if denom == 0 else np.dot(y, x) / denom

def nrmse(y, x):
    rng = np.max(y) - np.min(y)
    if rng == 0: return 0.0
    return np.linalg.norm(y - x) / rng

def corr(y, x):
    y0 = y - y.mean()
    x0 = x - x.mean()
    den = np.linalg.norm(y0) * np.linalg.norm(x0)
    return 0.0 if den == 0 else np.dot(y0, x0) / den


if __name__ == "__main__":
    psv_forward_modeling()