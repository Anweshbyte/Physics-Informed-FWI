#!/usr/bin/env python3
"""
analytical_p_seismogram.py

Compare numerical FD vertical velocity (seismogram.npy) with
analytical homogeneous 2-D P-wave Green's function seismogram.

Implements:
- Correct source scaling (multiply by FD F0 line force).
- Analytical displacement -> velocity conversion.
- Arrival alignment at t0 + q.
- Amplitude metrics in a common window (peak, RMS, correlation).
"""

import numpy as np
import matplotlib.pyplot as plt
import os

# ------------------ Model / source parameters (match FD run) ----------------
vp = 2700.0        # P-wave speed [m/s]
rho = 2000.0       # density [kg/m^3]
dx = 7.5          # grid spacing x [m]
dz = 7.5          # grid spacing z [m]
nx = 1001
nz = 1001
sx = nx // 2
sz = nz // 2
receiver_above = 100

f0 = 10.0
t0 = 1.2 / f0
dt = 0.0013
F0 = 1

# Filenames
num_seis_file = "seismogram.npy"
analytical_out_file = "analytical_p_seismogram.npy"
fig_out_file = "seismogram_comparison.png"

# ------------------ Load numerical FD seismogram ----------------------------
if not os.path.exists(num_seis_file):
    raise FileNotFoundError(f"{num_seis_file} not found. Run FD forward model first.")

seis_num = np.load(num_seis_file)   # FD vertical velocity
nt = len(seis_num)
t = np.arange(nt) * dt

# ------------------ Ricker source ------------------------------------------
def ricker(f0, t0, nt, dt):
    tt = np.arange(nt) * dt
    tau = tt - t0
    pi_f_tau = np.pi * f0 * tau
    return (1.0 - 2.0 * (pi_f_tau**2)) * np.exp(-(pi_f_tau**2))

src = ricker(f0, t0, nt, dt)

# ------------------ Analytical P-wave Green's function (displacement) -------
rx = sx
rz = sz - receiver_above
rz = int(np.clip(rz, 0, nz - 1))

r_m = abs((rz - sz) * dz)
if r_m == 0.0:
    r_m = dz
q = r_m / vp  # P-wave travel time

eps = 1e-12
G = np.zeros(nt, dtype=np.float64)
mask = t > q
G[mask] = (1.0 / (2.0 * np.pi * rho * vp**2)) / np.sqrt(np.maximum(t[mask]**2 - q**2, eps))

# ------------------ Convolution: analytic displacement ----------------------
seis_anal_disp = np.convolve(G, src, mode='full')[:nt] * dt
seis_anal_disp *= F0

# ------------------ Differentiate to get velocity ---------------------------
seis_anal_vel = np.gradient(seis_anal_disp, dt)

# Save analytical velocity seismogram
np.save(analytical_out_file, seis_anal_vel)
print(f"Analytical P velocity seismogram saved to '{analytical_out_file}'")

# ------------------ Arrival alignment --------------------------------------
t_arr = q + t0  # theoretical arrival time

# ------------------ Plot comparison ----------------------------------------
plt.figure(figsize=(11, 6))
plt.plot(t, seis_num, 'k-', linewidth=1.2, label='Numerical')
plt.plot(t, seis_anal_vel, 'r--', linewidth=1.0, label='Analytical')
# plt.axvline(t_arr, color='g', linestyle='--', label=f'P arrival (q+t0)={t_arr:.3f}s')
plt.xlabel("Time (s)")
plt.ylabel("Vertical velocity (m/s)")
plt.title("FD vs Analytical P-wave Seismogram (velocity comparison)")
plt.legend()
plt.grid(True)
plt.xlim(max(0, t_arr - 0.2), min(t[-1], t_arr + 0.6))
plt.savefig(fig_out_file, dpi=200)
plt.show()
print(f"Comparison figure saved to '{fig_out_file}'")

# ------------------ Amplitude metrics --------------------------------------
win_mask = (t >= t_arr - 0.05) & (t <= t_arr + 0.25)
if win_mask.sum() == 0:
    print("Warning: no samples in amplitude window")
else:
    num_win = seis_num[win_mask]
    ana_win = seis_anal_vel[win_mask]
    num_peak = np.abs(num_win).max()
    ana_peak = np.abs(ana_win).max()
    num_rms = np.sqrt(np.mean(num_win**2))
    ana_rms = np.sqrt(np.mean(ana_win**2))
    xcorr = np.corrcoef(num_win, ana_win)[0, 1]

    print(f"Peak amplitude (numerical):  {num_peak:.6e}")
    print(f"Peak amplitude (analytical): {ana_peak:.6e}")
    print(f"Peak ratio num/ana:          {num_peak/ana_peak:.3f}")
    print(f"RMS ratio num/ana:           {num_rms/ana_rms:.3f}")
    print(f"Cross-correlation:           {xcorr:.3f}")

print("Done.")