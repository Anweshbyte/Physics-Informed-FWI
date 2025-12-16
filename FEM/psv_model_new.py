import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from numba import njit
import time

USE_NUMBA = True
anim = False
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

def psv_forward_modeling():
    anim = False
    nx = 1001       # Number of grid points x
    nz = 1001       # Number of grid points z
    dx = 7.5      # Grid spacing in x 
    dz = 7.5      # Grid spacing in z 
    nt = 1001      # Number of time steps
    dt = 0.0013     # Time step
    vp = 2700.0    # P-wave velocity (m/s) 
    vs = 1700.0    # S-wave velocity (m/s)
    rho = 2000.0   # Density (kg/m^3)

    # --- Source Parameters ---
    f0 = 10.0      
    t0 = 1.2 / f0  # Time shift for the source
    sx = nx // 2   # Source x-position 
    sz = nz // 2   # Source z-position 

    npml = 20      
    cpml_r = 1e-10  
    cpml_n = 4.0   
    cpml_alpha_max = 2.0 * np.pi * f0  

    max_vel = vp
    courant_num = max_vel * dt * np.sqrt(1.0 / dx**2 + 1.0 / dz**2)
    print(f"Courant Number: {courant_num:.4f}")
    if courant_num > 1.0:
        print("Warning: (Courant number > 1).")

    lam = rho * (vp**2 - 2 * vs**2)
    mu = rho * vs**2
    c11 = lam + 2 * mu
    c13 = lam
    c33 = lam + 2 * mu
    c55 = mu
    h = dx
    lambda_s_min = vs / f0
    pts_per_lambda_s = lambda_s_min / h
    if pts_per_lambda_s < 5.0:
        print(f"Grid too coarse for S, only {pts_per_lambda_s:.2f} pts/λs (<5 required).")
    else:
        print(f"Grid OK for S. {pts_per_lambda_s:.2f} pts/λs (≥5 required).")

    dt_crit = 0.606 * h / vp
    if dt >= dt_crit:
        print(f"Time step too large! dt={dt:.6f}, must be < {dt_crit:.6f}.")
    else:
        print(f"Time step OK. dt={dt:.6f}, stability limit={dt_crit:.6f}")

    frac_dt = dt / dt_crit
    if 0.5 <= frac_dt <= 0.75:
        print(f"dt is {frac_dt*100:.1f}% of stability limit (recommended range).")
    elif frac_dt < 0.5:
        print(f"dt is only {frac_dt*100:.1f}% of stability limit (stable, but may be inefficient).")
    else:
        print(f"dt is {frac_dt*100:.1f}% of stability limit (stable but may cause dispersion issues).")

    # (4) Courant number check (geometric CFL for 2D)
    max_vel = vp
    courant_num = max_vel * dt * np.sqrt(1.0 / dx**2 + 1.0 / dz**2)
    print(f"Courant Number: {courant_num:.4f}")
    if courant_num > 1.0:
        print("Warning: Courant number > 1 (unstable in 2D CFL sense).")
    else:
        print("Courant number <= 1 (CFL safe).")

    c = np.array([1.125, -0.046875])

    d_x, k_x, alpha_x = calculate_cpml_params(nx, npml, dx, cpml_r, cpml_n, cpml_alpha_max, vp)
    a_x, b_x = calculate_cpml_coefficients(d_x, k_x, alpha_x, dt)

    d_z, k_z, alpha_z = calculate_cpml_params(nz, npml, dz, cpml_r, cpml_n, cpml_alpha_max, vp)
    a_z, b_z = calculate_cpml_coefficients(d_z, k_z, alpha_z, dt)
    
    # --- Run the core simulation ---
    start_time = time.time()
    
    global simulation_loop_cpml
    vz_snapshots, seismograms = simulation_loop_cpml(nx, nz, dx, dz, nt, dt, c,
                                        c11, c13, c33, c55, rho,
                                        sx, sz, f0, t0, 
                                        a_x, b_x, k_x, a_z, b_z, k_z,
                                        npml)  
    
    # Save seismogram
    np.save("seismogram.npy", seismograms)
    print("Seismogram saved as 'seismogram.npy'")

    # Quick plot
    t = np.arange(nt) * dt
    plt.figure()
    plt.plot(t, seismograms, 'k')
    plt.xlabel("Time (s)")
    plt.ylabel("Vz at receiver")
    plt.title("Seismogram at receiver (100 grid points above source)")
    plt.grid()
    plt.savefig("seismogram.png", dpi=150)
    plt.close()

    end_time = time.time()
    print(f"Simulation finished in {end_time - start_time:.2f} seconds.")

    try:
        vz_snapshots = vz_snapshots.astype(np.float32)
    except Exception:
        vz_snapshots = np.array(vz_snapshots, dtype=np.float32)
    if(anim):
        # --- Create and Save Animation ---
        print("Creating animation...")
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

        plt.close(fig)

# --- Simulation core (non-jitted version) ---
def simulation_loop_cpml_py(nx, nz, dx, dz, nt, dt, c, c11, c13, c33, c55, rho,
                           sx, sz, f0, t0, a_x, b_x, k_x, a_z, b_z, k_z, npml):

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
    vz_snapshots = np.zeros((n_snapshots, nz, nx), dtype=np.float32)

    # --- Receiver setup ---
    rx, rz = sx, sz - 100   # Receiver 100 grid points above source
    # ensure receiver indices are inside the grid
    if rx < 0: rx = 0
    if rx >= nx: rx = nx - 1
    if rz < 0: rz = 0
    if rz >= nz: rz = nz - 1

    seismogram = np.zeros(nt, dtype=np.float32)

    # main time loop
    for it in range(nt):
        # --- stress updates from velocities (first half) ---
        for i in range(2, nx - 2):
            for j in range(2, nz - 2):
                # velocity derivatives (finite-difference)
                dvx_dx = (c[0] * (vx[i, j] - vx[i-1, j]) + c[1] * (vx[i+1, j] - vx[i-2, j])) / dx
                dvz_dz = (c[0] * (vz[i, j] - vz[i, j-1]) + c[1] * (vz[i, j+1] - vz[i, j-2])) / dz

                psi_txx_x[i, j] = b_x[i] * psi_txx_x[i, j] + a_x[i] * dvx_dx
                psi_tzz_z[i, j] = b_z[j] * psi_tzz_z[i, j] + a_z[j] * dvz_dz

                dvx_dx_cpml = dvx_dx / k_x[i] + psi_txx_x[i, j]
                dvz_dz_cpml = dvz_dz / k_z[j] + psi_tzz_z[i, j]

                txx[i, j] += dt * (c11 * dvx_dx_cpml + c13 * dvz_dz_cpml)
                tzz[i, j] += dt * (c13 * dvx_dx_cpml + c33 * dvz_dz_cpml)

                # shear derivatives
                dvz_dx = (c[0] * (vz[i+1, j] - vz[i, j]) + c[1] * (vz[i+2, j] - vz[i-1, j])) / dx
                dvx_dz = (c[0] * (vx[i, j+1] - vx[i, j]) + c[1] * (vx[i, j+2] - vx[i, j-1])) / dz

                psi_txz_x[i, j] = b_x[i] * psi_txz_x[i, j] + a_x[i] * dvz_dx
                psi_txz_z[i, j] = b_z[j] * psi_txz_z[i, j] + a_z[j] * dvx_dz

                dvz_dx_cpml = dvz_dx / k_x[i] + psi_txz_x[i, j]
                dvx_dz_cpml = dvx_dz / k_z[j] + psi_txz_z[i, j]

                txz[i, j] += dt * c55 * (dvz_dx_cpml + dvx_dz_cpml)

        # --- source injection at single point (sx, sz) ---
        # ensure indices within bounds
        F0 = 1.0  # Newton
        body_force = (F0 * src[it]) / (dx * dz)
        vz[sx, sz] += (dt / rho) * body_force

        # --- velocity updates from stresses (second half) ---
        for i in range(2, nx - 2):
            for j in range(2, nz - 2):
                dtxx_dx = (c[0] * (txx[i+1, j] - txx[i, j]) + c[1] * (txx[i+2, j] - txx[i-1, j])) / dx
                dtxz_dz = (c[0] * (txz[i, j] - txz[i, j-1]) + c[1] * (txz[i, j+1] - txz[i, j-2])) / dz
                dtzz_dz = (c[0] * (tzz[i, j+1] - tzz[i, j]) + c[1] * (tzz[i, j+2] - tzz[i, j-1])) / dz
                dtxz_dx = (c[0] * (txz[i, j] - txz[i-1, j]) + c[1] * (txz[i+1, j] - txz[i-2, j])) / dx

                psi_vx_x[i, j] = b_x[i] * psi_vx_x[i, j] + a_x[i] * dtxx_dx
                psi_vx_z[i, j] = b_z[j] * psi_vx_z[i, j] + a_z[j] * dtxz_dz
                psi_vz_x[i, j] = b_x[i] * psi_vz_x[i, j] + a_x[i] * dtxz_dx
                psi_vz_z[i, j] = b_z[j] * psi_vz_z[i, j] + a_z[j] * dtzz_dz

                dtxx_dx_cpml = dtxx_dx / k_x[i] + psi_vx_x[i, j]
                dtxz_dz_cpml = dtxz_dz / k_z[j] + psi_vx_z[i, j]
                dtxz_dx_cpml = dtxz_dx / k_x[i] + psi_vz_x[i, j]
                dtzz_dz_cpml = dtzz_dz / k_z[j] + psi_vz_z[i, j]

                vx[i, j] += (dt / rho) * (dtxx_dx_cpml + dtxz_dz_cpml)
                vz[i, j] += (dt / rho) * (dtxz_dx_cpml + dtzz_dz_cpml)

        # record receiver trace (vertical velocity at receiver)
        seismogram[it] = vz[rx, rz]

        # store snapshot every snapshot_interval
        if it % snapshot_interval == 0:
            snapshot_index = it // snapshot_interval
            # note vz shape is (nx, nz), transpose to (nz, nx) to match image coords
            vz_snapshots[snapshot_index, :, :] = vz.T

    return vz_snapshots, seismogram

if USE_NUMBA:
    try:
        simulation_loop_cpml = njit(simulation_loop_cpml_py)
    except Exception as e:
        print("Numba error:", e)
        simulation_loop_cpml = simulation_loop_cpml_py
else:
    simulation_loop_cpml = simulation_loop_cpml_py


if __name__ == "__main__":
    psv_forward_modeling()