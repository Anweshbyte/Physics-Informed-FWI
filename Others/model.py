# JITted 2D PSV forward-model (velocity-stress formulation) + seismogram plot
# The code tries to use numba for jitting; if numba isn't available it falls back to pure numpy.
# It runs a small example (fast) so you immediately get a seismogram plot.

import numpy as np
import matplotlib.pyplot as plt

try:
    from numba import njit, prange
    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False

# --- helper: ricker source ---
def ricker(ft, f0):
    """Ricker (Mexican hat) wavelet centered at ft"""
    t = ft
    a = (np.pi * f0 * t)
    return (1.0 - 2.0 * a**2) * np.exp(-a**2)

# --- core finite-difference update (vectorized/njitted variant) ---
def make_forward(nx, nz, nt, dx, dz, dt, np_boundary,
                 vp0, vs0, rho0, peak_freq, src_x, src_z, recs):
    """
    Build and return a forward simulate function that advances the wavefield and records seismograms.
    We'll implement a velocity-stress 2D isotropic elastic solver for PSV (vx, vz, txx, tzz, txz).
    """
    # 4th-order FD coefficients (same style as the C++ code)
    c1 = 9.0/8.0
    c2 = -1.0/24.0

    # Domain full size including boundaries
    nx_full = nx + 2*np_boundary
    nz_full = nz + 2*np_boundary

    # Allocate arrays
    vx = np.zeros((nx_full, nz_full), dtype=np.float64)
    vz = np.zeros((nx_full, nz_full), dtype=np.float64)
    txx = np.zeros((nx_full, nz_full), dtype=np.float64)
    tzz = np.zeros((nx_full, nz_full), dtype=np.float64)
    txz = np.zeros((nx_full, nz_full), dtype=np.float64)

    # Material properties (constant here, but you can pass 2D arrays)
    vp = np.ones((nx_full, nz_full), dtype=np.float64) * vp0
    vs = np.ones((nx_full, nz_full), dtype=np.float64) * vs0
    rho = np.ones((nx_full, nz_full), dtype=np.float64) * rho0

    mu = vs**2 * rho
    lm = vp**2 * rho
    la = lm - 2*mu

    b_vx = 1.0 / rho
    b_vz = b_vx.copy()

    # Taper / absorbing boundary (simple exponential taper)
    taper = np.ones((nx_full, nz_full), dtype=np.float64)
    for idb in range(np_boundary):
        val = np.exp(-((np_boundary - idb)/float(np_boundary))**2 * 4.0)
        taper[idb: nx_full-idb, idb: nz_full-idb] = np.minimum(taper[idb: nx_full-idb, idb: nz_full-idb], val)

    # Prepare source time function (stf) and time axis
    t = np.arange(nt) * dt
    f0 = peak_freq
    stf = np.array([ricker(tt - 1.4/f0, f0) for tt in t], dtype=np.float64)

    # Receivers: list of (ix, iz) in full grid coordinates
    recs_idx = [(rx + np_boundary, rz + np_boundary) for (rx, rz) in recs]

    # Storage for seismograms (we'll integrate velocity into displacement like original code)
    nr = len(recs_idx)
    rtf_ux = np.zeros((nr, nt), dtype=np.float64)
    rtf_uz = np.zeros((nr, nt), dtype=np.float64)

    # Build update function (njit if available)
    if NUMBA_AVAILABLE:
        @njit(parallel=True)
        def forward_loop(vx, vz, txx, tzz, txz, vp, vs, rho, mu, lm, la,
                         b_vx, b_vz, taper, stf, t, rtf_ux, rtf_uz,
                         nx_full, nz_full, nt, dx, dz, dt, c1, c2,
                         src_x, src_z, recs_idx):
            for it in range(nt):
                # Update stresses (interior)
                for ix in prange(2, nx_full-2):
                    for iz in prange(2, nz_full-2):
                        idx = ix
                        idz = iz
                        txx[ix,iz] = taper[ix,iz] * (txx[ix,iz] + dt * (lm[ix,iz] * (c1*(vx[ix+1,iz] - vx[ix,iz]) + c2*(vx[ix-1,iz] - vx[ix+2,iz]))/dx + la[ix,iz] * (c1*(vz[ix,iz] - vz[ix,iz-1]) + c2*(vz[ix,iz-2] - vz[ix,iz+1]))/dz))
                        tzz[ix,iz] = taper[ix,iz] * (tzz[ix,iz] + dt * (la[ix,iz] * (c1*(vx[ix+1,iz] - vx[ix,iz]) + c2*(vx[ix-1,iz] - vx[ix+2,iz]))/dx + lm[ix,iz] * (c1*(vz[ix,iz] - vz[ix,iz-1]) + c2*(vz[ix,iz-2] - vz[ix,iz+1]))/dz))
                        txz[ix,iz] = taper[ix,iz] * (txz[ix,iz] + dt * mu[ix,iz] * ((c1*(vx[ix,iz+1] - vx[ix,iz]) + c2*(vx[ix,iz-1] - vx[ix,iz+2]))/dz + (c1*(vz[ix,iz] - vz[ix-1,iz]) + c2*(vz[ix-2,iz] - vz[ix+1,iz]))/dx))

                # Update velocities
                for ix in prange(2, nx_full-2):
                    for iz in prange(2, nz_full-2):
                        vx[ix,iz] = taper[ix,iz] * (vx[ix,iz] + b_vx[ix,iz] * dt * ((c1*(txx[ix,iz] - txx[ix-1,iz]) + c2*(txx[ix-2,iz] - txx[ix+1,iz]))/dx + (c1*(txz[ix,iz] - txz[ix,iz-1]) + c2*(txz[ix,iz-2] - txz[ix,iz+1]))/dz))
                        vz[ix,iz] = taper[ix,iz] * (vz[ix,iz] + b_vz[ix,iz] * dt * ((c1*(txz[ix+1,iz] - txz[ix,iz]) + c2*(txz[ix-1,iz] - txz[ix+2,iz]))/dx + (c1*(tzz[ix,iz+1] - tzz[ix,iz]) + c2*(tzz[ix,iz-1] - tzz[ix,iz+2]))/dz))

                # Inject source as a vertical force-like moment (simple)
                sx = src_x + 0  # already in full coords
                sz = src_z + 0
                # distribute to nearby grid points (simple)
                vx[sx, sz] += stf[it] * dt / (dx*dz)
                vz[sx, sz] += stf[it] * dt / (dx*dz)

                # Record seismograms (integrate velocity to get displacement)
                for ir in range(len(recs_idx)):
                    rx, rz = recs_idx[ir]
                    if it == 0:
                        rtf_ux[ir, it] = dt * vx[rx, rz] / (dx * dz)
                        rtf_uz[ir, it] = dt * vz[rx, rz] / (dx * dz)
                    else:
                        rtf_ux[ir, it] = rtf_ux[ir, it-1] + dt * vx[rx, rz] / (dx * dz)
                        rtf_uz[ir, it] = rtf_uz[ir, it-1] + dt * vz[rx, rz] / (dx * dz)

            return rtf_ux, rtf_uz

        return lambda : forward_loop(vx, vz, txx, tzz, txz, vp, vs, rho, mu, lm, la,
                                     b_vx, b_vz, taper, stf, t, rtf_ux, rtf_uz,
                                     nx_full, nz_full, nt, dx, dz, dt, c1, c2,
                                     src_x+np_boundary, src_z+np_boundary, np.array(recs_idx, dtype=np.int64))
    else:
        # Numpy implementation (fallback)
        def forward_loop_np():
            for it in range(nt):
                # Update stresses (interior)
                for ix in range(2, nx_full-2):
                    for iz in range(2, nz_full-2):
                        txx[ix,iz] = taper[ix,iz] * (txx[ix,iz] + dt * (lm[ix,iz] * (c1*(vx[ix+1,iz] - vx[ix,iz]) + c2*(vx[ix-1,iz] - vx[ix+2,iz]))/dx + la[ix,iz] * (c1*(vz[ix,iz] - vz[ix,iz-1]) + c2*(vz[ix,iz-2] - vz[ix,iz+1]))/dz))
                        tzz[ix,iz] = taper[ix,iz] * (tzz[ix,iz] + dt * (la[ix,iz] * (c1*(vx[ix+1,iz] - vx[ix,iz]) + c2*(vx[ix-1,iz] - vx[ix+2,iz]))/dx + lm[ix,iz] * (c1*(vz[ix,iz] - vz[ix,iz-1]) + c2*(vz[ix,iz-2] - vz[ix,iz+1]))/dz))
                        txz[ix,iz] = taper[ix,iz] * (txz[ix,iz] + dt * mu[ix,iz] * ((c1*(vx[ix,iz+1] - vx[ix,iz]) + c2*(vx[ix,iz-1] - vx[ix,iz+2]))/dz + (c1*(vz[ix,iz] - vz[ix-1,iz]) + c2*(vz[ix-2,iz] - vz[ix+1,iz]))/dx))

                # Update velocities
                for ix in range(2, nx_full-2):
                    for iz in range(2, nz_full-2):
                        vx[ix,iz] = taper[ix,iz] * (vx[ix,iz] + b_vx[ix,iz] * dt * ((c1*(txx[ix,iz] - txx[ix-1,iz]) + c2*(txx[ix-2,iz] - txx[ix+1,iz]))/dx + (c1*(txz[ix,iz] - txz[ix,iz-1]) + c2*(txz[ix,iz-2] - txz[ix,iz+1]))/dz))
                        vz[ix,iz] = taper[ix,iz] * (vz[ix,iz] + b_vz[ix,iz] * dt * ((c1*(txz[ix+1,iz] - txz[ix,iz]) + c2*(txz[ix-1,iz] - txz[ix+2,iz]))/dx + (c1*(tzz[ix,iz+1] - tzz[ix,iz]) + c2*(tzz[ix,iz-1] - tzz[ix,iz+2]))/dz))

                # Inject source
                sx = src_x + np_boundary
                sz = src_z + np_boundary
                vx[sx, sz] += stf[it] * dt / (dx*dz)
                vz[sx, sz] += stf[it] * dt / (dx*dz)

                # Record
                for ir in range(len(recs_idx)):
                    rx, rz = recs_idx[ir]
                    if it == 0:
                        rtf_ux[ir, it] = dt * vx[rx, rz] / (dx * dz)
                        rtf_uz[ir, it] = dt * vz[rx, rz] / (dx * dz)
                    else:
                        rtf_ux[ir, it] = rtf_ux[ir, it-1] + dt * vx[rx, rz] / (dx * dz)
                        rtf_uz[ir, it] = rtf_uz[ir, it-1] + dt * vz[rx, rz] / (dx * dz)

            return rtf_ux, rtf_uz

        return forward_loop_np

# --- Run a small example and plot seismogram ---
# Model/settings (small so it runs quickly here)
nx = 80          # inner x
nz = 80          # inner z
np_boundary = 10
nt = 600
dx = 10.0
dz = 10.0
dt = 0.001
vp0 = 2500.0
vs0 = 1400.0
rho0 = 2200.0
peak_freq = 10.0

# Source/receivers (in inner grid coordinates)
src_x = nx//2
src_z = nz//2
# place a line of receivers at surface (z=5 inside inner domain)
recs = [(int(nx*0.1 + i), 5) for i in range(10)]  # 10 receivers

forward = make_forward(nx, nz, nt, dx, dz, dt, np_boundary,
                       vp0, vs0, rho0, peak_freq, src_x, src_z, recs)

# Run forward simulation (this may be jitted and fast if numba is available)
rtf_ux, rtf_uz = forward()

# Plot one receiver seismogram (vertical component) as function of time
time = np.arange(nt) * dt
receiver_to_plot = 5  # index 0..nr-1

plt.figure(figsize=(8,4))
plt.plot(time, rtf_uz[receiver_to_plot, :])
plt.xlabel("Time (s)")
plt.ylabel("Displacement (vertical, arbitrary units)")
plt.title("Seismogram at receiver index %d (vertical component)" % receiver_to_plot)
plt.grid(True)
plt.show()

# Also show a wiggle plot of all receivers (vertical)
plt.figure(figsize=(8,6))
offset = 0.02 * np.max(np.abs(rtf_uz))  # small offset
for i in range(rtf_uz.shape[0]):
    plt.plot(time, rtf_uz[i,:] + i*offset)
plt.xlabel("Time (s)")
plt.ylabel("Receiver index (offset applied)")
plt.title("Wiggle plot (vertical) for all receivers")
plt.show()

# Print whether numba was used
print("Numba available:", NUMBA_AVAILABLE)