import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def simulate_1d_wave(nx=201, nt=4000, c=1.0, L=1.0, T=1.0):
    dx = L / (nx - 1)
    dt = T / (nt - 1)
    CFL = c * dt / dx
    if CFL > 1.0:
        raise ValueError("CFL>1 (unstable)")
    x = np.linspace(0, L, nx)
    u = np.exp(-100 * (x - 0.5) ** 2)
    u_old = u.copy()
    u_new = np.zeros_like(u)
    v0 = np.zeros_like(u)
    # first step
    u_new[1:-1] = u[1:-1] + dt * v0[1:-1] + 0.5 * (c * dt / dx) ** 2 * (u[2:] - 2 * u[1:-1] + u[:-2])
    u_old[:] = u
    u[:] = u_new
    snapshots = []
    for n in range(1, nt):
        u_new[1:-1] = (2 * u[1:-1] - u_old[1:-1] +
                       (CFL ** 2) * (u[2:] - 2 * u[1:-1] + u[:-2]))
        u_new[0] = 0.0
        u_new[-1] = 0.0
        u_old[:] = u
        u[:] = u_new
        if n % 10 == 0:
            snapshots.append(u.copy())
    return np.array(snapshots), x, np.linspace(0, T, nt)[::10]

# run solver
U_snap, xgrid, tgrid = simulate_1d_wave(nx=201, nt=4000, c=1.0, L=1.0, T=1.0)

# animation
fig, ax = plt.subplots()
line, = ax.plot([], [], lw=2)
ax.set_xlim(0, 1)
ax.set_ylim(-1.2, 1.2)
ax.set_xlabel("x")
ax.set_ylabel("u(x,t)")

def init():
    line.set_data([], [])
    return line,

def animate(i):
    line.set_data(xgrid, U_snap[i])
    ax.set_title(f"t = {tgrid[i]:.3f}")
    return line,

ani = FuncAnimation(fig, animate, init_func=init,
                    frames=len(tgrid), interval=30, blit=True)
plt.show()