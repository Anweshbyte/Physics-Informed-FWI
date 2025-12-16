"""
levander_cpml.py

2D staggered-grid, 4th-order spatial, velocity-stress elastic solver
(Levander-style) with CPML absorbing boundary and CFL stability checks.

- tau_xx, tau_zz, tau_xz on cell centers (nx,nz)
- vx on x-faces (nx+1,nz)
- vz on z-faces (nx,nz+1)
- padded computational grid includes NPML layers on each side
- 4th-order centered differences for interior points using explicit indexing (no np.roll)
- CPML implemented with memory variables for derivatives in x and z directions
- Ricker source injected into tau_xx and tau_zz (diagonal-stress source)
- Receivers record tau_zz (can be changed)

Author: ChatGPT (implementation based on Levander-style scheme + CPML)
"""
import numpy as np
import matplotlib.pyplot as plt


def ricker(f0, t):
    a = np.pi * f0 * (t - 1.0 / f0)
    return (1.0 - 2.0 * a ** 2) * np.exp(-a ** 2)


def cfl_dt_estimate(vp, vs, dx, dz, order=4, safety=0.5):
    """
    Conservative dt estimate for stability.
    order: FD spatial order (affects CFL, higher order -> slightly lower max dt).
    safety: fractional safety factor (0.5 by default).
    Returns recommended dt.
    """
    vmax = max(vp, vs)
    # rough factor for 2D staggered 4th-order: use sqrt(2) factor for diagonal propagation
    dt_max = min(dx, dz) / (vmax * np.sqrt(2.0))
    return safety * dt_max


def make_cpml_profile(n, npml, d0_factor=1.5, power=2):
    """
    Make 1D CPML profile sigma(x) for npml layers (size n includes npml on both ends).
    Returns array of length n with sigma = 0 in interior and graded sigma in PML.
    d0_factor scales the maximum sigma (tunable).
    power chooses polynomial order (2 is common).
    """
    sigma = np.zeros(n, dtype=np.float32)
    # interior region is center: pml occupies first npml and last npml points
    for i in range(npml):
        x = (npml - 0.5 - i) / npml  # from ~1 down to small
        s = (x ** power)
        sigma[i] = s
        sigma[-1 - i] = s
    # scale so that max sigma corresponds to d0_factor * v / dx in calling code
    return sigma


def add_padding(shape, npml):
    """Return padded shape for computational arrays"""
    nx, nz = shape
    return nx + 2 * npml, nz + 2 * npml


def idx_phys(off, i, j):
    """Translate physical indices (i,j) to padded grid indices by adding offset."""
    return i + off, j + off


def create_derivative_operators(nxp, nzp, dx, dz):
    """
    Create index ranges for 4th-order centered differences (interior indices)
    We'll compute derivatives by explicit indexing in loops or vectorized slices.
    For simplicity we won't precompute sparse matrices; we'll apply stencils via slicing.
    """
    # We'll rely on explicit slices in update loops.
    return None


def run_levander_cpml(nx=101, nz=101, dx=10.0, dz=10.0,
                      npml=20, nt=1000, f0=10.0, dt=None,
                      vp=2000.0, vs=1000.0, rho=2000.0,
                      src_loc=None, rec_locs=None,
                      cpml_power=2, cpml_d0_factor=2.0,
                      save_snapshot_at=None, verbose=True):
    """
    Main solver with CPML.

    Inputs are in physical grid units (nx,nz) without PML.
    npml: number of CPML grid layers on each side
    cpml_d0_factor: scales sigma_max = cpml_d0_factor * (vmax / min(dx,dz))
    cpml_power: polynomial grading exponent (2 is common)
    """

    # Derived padded grid sizes
    nxp, nzp = add_padding((nx, nz), npml)
    off = npml  # offset to map physical -> padded indices

    # Estimates / stability
    vmax = max(vp, vs)
    if dt is None:
        dt = cfl_dt_estimate(vp, vs, dx, dz, order=4, safety=0.45)
        if verbose:
            print(f"[CFL] Suggested dt = {dt:.6e} s (safety ~0.45).")

    # quick CFL check: warn if dt too large relative to dx/min speed
    dt_suggest = cfl_dt_estimate(vp, vs, dx, dz, order=4, safety=0.8)
    if dt > dt_suggest:
        print(f"[WARNING] dt ({dt:.3e}) larger than conservative recommended ({dt_suggest:.3e}). "
              "Simulation may be unstable. Consider reducing dt.")

    # Material parameters (homogeneous here; can be arrays)
    mu = rho * vs ** 2
    lam = rho * (vp ** 2 - 2.0 * vs ** 2)
    b = 1.0 / rho

    # Create fields on padded grid
    # stresses on centers (nxp, nzp)
    tau_xx = np.zeros((nxp, nzp), dtype=np.float32)
    tau_zz = np.zeros((nxp, nzp), dtype=np.float32)
    tau_xz = np.zeros((nxp, nzp), dtype=np.float32)

    # velocities on faces: vx size (nxp+1, nzp) ; vz size (nxp, nzp+1)
    vx = np.zeros((nxp + 1, nzp), dtype=np.float32)
    vz = np.zeros((nxp, nzp + 1), dtype=np.float32)

    # CPML sigma profiles (1D then outer-product)
    sigma_x_1d = make_cpml_profile(nxp, npml, power=cpml_power)
    sigma_z_1d = make_cpml_profile(nzp, npml, power=cpml_power)

    # scale sigma_max relative to vmax and grid spacing
    sigma_x_1d *= cpml_d0_factor * vmax / dx
    sigma_z_1d *= cpml_d0_factor * vmax / dz

    # Make 2D sigma arrays at centers (size nxp x nzp)
    sigma_x = np.tile(sigma_x_1d[:, None], (1, nzp))
    sigma_z = np.tile(sigma_z_1d[None, :], (nxp, 1))

    # CPML memory variables (psi) for derivatives
    # We'll maintain psi arrays corresponding to the derivative terms we compute:
    # - psi_tx_x : memory for d(tau_xx)/dx used when updating vx
    # - psi_txz_z : memory for d(tau_xz)/dz used when updating vx
    # - psi_txz_x : memory for d(tau_xz)/dx used when updating vz
    # - psi_tz_z : memory for d(tau_zz)/dz used when updating vz
    # And similarly for derivatives of velocities when updating stresses
    psi_txx_x = np.zeros((nxp + 1, nzp), dtype=np.float32)  # for d(tau_xx)/dx at vx faces
    psi_txz_z = np.zeros((nxp + 1, nzp), dtype=np.float32)  # for d(tau_xz)/dz at vx faces

    psi_txz_x = np.zeros((nxp, nzp + 1), dtype=np.float32)  # for d(tau_xz)/dx at vz faces
    psi_tzz_z = np.zeros((nxp, nzp + 1), dtype=np.float32)  # for d(tau_zz)/dz at vz faces

    # For stresses updating (derivatives of velocities)
    psi_vx_x = np.zeros((nxp, nzp), dtype=np.float32)  # d(vx)/dx at centers
    psi_vz_z = np.zeros((nxp, nzp), dtype=np.float32)  # d(vz)/dz at centers
    psi_vx_z = np.zeros((nxp, nzp), dtype=np.float32)  # d(vx)/dz at centers
    psi_vz_x = np.zeros((nxp, nzp), dtype=np.float32)  # d(vz)/dx at centers

    # Precompute damping factors for psi update: b = exp(-sigma*dt), a = sigma*(b - 1)/dx (approx)
    # We'll compute local coefficients inside the timestep since sigma varies spatially.
    # For face-based sigma, we need sigma values at face locations. Approximate by averaging nearby center sigmas.

    # Source and receivers (physical grid indices)
    if src_loc is None:
        src_loc = (nx // 2, nz // 2)
    sx_phys, sz_phys = src_loc
    sx, sz = idx_phys(off, sx_phys, sz_phys)

    if rec_locs is None:
        rec_locs_phys = [(i, 2) for i in range(0, nx, max(1, nx // 20))]
    else:
        rec_locs_phys = rec_locs
    rec_locs = [idx_phys(off, int(rx), int(rz)) for rx, rz in rec_locs_phys]
    nrec = len(rec_locs)
    rec = np.zeros((nt, nrec), dtype=np.float32)

    # Time axis and wavelet
    t = np.arange(nt) * dt
    wavelet = ricker(f0, t)

    # Helper: 4th-order central difference in x for center-defined fields, returning derivative at faces (i+1/2)
    # We'll implement stencils using slices and padded grid to avoid roll.
    # For derivative in x of a center field 'f' producing values at vx faces (i from 0..nxp)
    # Use standard 5-point first-derivative for interior points (needs indices i-2..i+2 on centers).
    # For faces we will compute derivative at face midpoints by averaging adjacent center derivatives.
    # Implementation strategy: compute d/dx at center indices (same resolution as centers) using 4th-order,
    # then average to faces.

    def dx4_center(f, dx):
        """Return d/dx at center grid points (same shape as f), 4th-order using padded array."""
        # f shape (nxp, nzp)
        d = np.zeros_like(f, dtype=np.float32)
        # indices where 4th-order centered stencil fits: i=2..nxp-3
        d[2:-2, :] = (-f[4:, :] + 8.0 * f[3:-1, :] - 8.0 * f[1:-3, :] + f[0:-4, :]) / (12.0 * dx)
        # Near boundaries use 2nd-order one-sided approximations (2nd order)
        # left boundary (i=0,1)
        d[0, :] = ( -3.0*f[0,:] + 4.0*f[1,:] - f[2,:]) / (2.0*dx)
        d[1, :] = ( -3.0*f[1,:] + 4.0*f[2,:] - f[3,:]) / (2.0*dx)
        # right boundary
        d[-1, :] = ( 3.0*f[-1,:] - 4.0*f[-2,:] + f[-3,:]) / (2.0*dx)
        d[-2, :] = ( 3.0*f[-2,:] - 4.0*f[-3,:] + f[-4,:]) / (2.0*dx)
        return d

    def dz4_center(f, dz):
        d = np.zeros_like(f, dtype=np.float32)
        d[:, 2:-2] = (-f[:, 4:] + 8.0 * f[:, 3:-1] - 8.0 * f[:, 1:-3] + f[:, 0:-4]) / (12.0 * dz)
        d[:, 0] = (-3.0*f[:,0] + 4.0*f[:,1] - f[:,2]) / (2.0*dz)
        d[:, 1] = (-3.0*f[:,1] + 4.0*f[:,2] - f[:,3]) / (2.0*dz)
        d[:, -1] = (3.0*f[:,-1] - 4.0*f[:,-2] + f[:,-3]) / (2.0*dz)
        d[:, -2] = (3.0*f[:,-2] - 4.0*f[:,-3] + f[:,-4]) / (2.0*dz)
        return d

    # Time stepping
    for it in range(nt):
        # ---------------- velocities update: v^{n+1/2} = v^{n-1/2} + dt * b * (div tau) ----------------
        # compute derivatives of stresses at centers (d(tau_xx)/dx, d(tau_xz)/dz) then average to faces

        dtxx_dx_center = dx4_center(tau_xx, dx)   # shape (nxp,nzp)
        dtxz_dz_center = dz4_center(tau_xz, dz)

        # average to vx face locations (i+1/2): take average of adjacent center derivatives
        # vx shape (nxp+1, nzp) -> faces indices 0..nxp
        # for faces 1..nxp-1 we use 0.5*(center[i-1] + center[i])
        dtxx_dx_face = np.zeros_like(vx)
        dtxz_dz_face = np.zeros_like(vx)

        # interior faces
        dtxx_dx_face[1:-1, :] = 0.5 * (dtxx_dx_center[0:-1, :] + dtxx_dx_center[1:, :])
        dtxz_dz_face[1:-1, :] = 0.5 * (dtxz_dz_center[0:-1, :] + dtxz_dz_center[1:, :])

        # boundary faces: copy nearest center derivative (simple choice)
        dtxx_dx_face[0, :] = dtxx_dx_center[0, :]
        dtxx_dx_face[-1, :] = dtxx_dx_center[-1, :]
        dtxz_dz_face[0, :] = dtxz_dz_center[0, :]
        dtxz_dz_face[-1, :] = dtxz_dz_center[-1, :]

        # CPML memory update for these face-derivatives (apply sigma blending at face positions)
        # approximate sigma at face by averaging adjacent center sigma_x
        sigma_x_face = np.zeros_like(dtxx_dx_face)
        sigma_x_face[1:-1, :] = 0.5 * (sigma_x[0:-1, :] + sigma_x[1:, :])
        sigma_x_face[0, :] = sigma_x[0, :]
        sigma_x_face[-1, :] = sigma_x[-1, :]

        sigma_z_face = np.zeros_like(dtxx_dx_face)
        sigma_z_face[:, :] = 0.5 * (sigma_z + np.pad(sigma_z, ((0,0),(0,0)))[...])  # trivial but keep shape
        # For d/dz term memory uses sigma_z at centers averaged; for simplicity set sigma_z_face = sigma_z averaged in z
        sigma_z_face[1:-1, :] = sigma_z_face[1:-1, :]  # no-op to keep shape consistent

        # compute b coefficients
        bx = np.exp(-sigma_x_face * dt)
        bz = np.exp(-sigma_z * dt)  # shapes differ; we'll use sigma_z at centers below as needed

        # Update psi memory variables for vx faces
        # psi_txx_x and psi_txz_z are used to modify derivative contributions inside PML
        # Here we update them using simple exponential decay model:
        psi_txx_x = psi_txx_x * bx + (1.0 - bx) * dtxx_dx_face
        psi_txz_z = psi_txz_z * bx + (1.0 - bx) * dtxz_dz_face

        # Effective derivative inside CPML is (d + psi) (this is a standard pragmatic choice)
        eff_dtxx_dx_face = dtxx_dx_face + psi_txx_x
        eff_dtxz_dz_face = dtxz_dz_face + psi_txz_z

        ax = b * (eff_dtxx_dx_face + eff_dtxz_dz_face)
        vx += dt * ax  # half-step update
        # no explicit vx damping here (CPML handles)

        # --------- vz update: use d(tau_xz)/dx and d(tau_zz)/dz averaged to vz faces -----------
        dtxz_dx_center = dx4_center(tau_xz, dx)
        dtzz_dz_center = dz4_center(tau_zz, dz)

        dtxz_dx_face_z = np.zeros_like(vz)
        dtzz_dz_face = np.zeros_like(vz)

        # faces in z direction indexing: vz shape (nxp, nzp+1): faces in z 0..nzp
        dtxz_dx_face_z[:, 1:-1] = 0.5 * (dtxz_dx_center[:, 0:-1] + dtxz_dx_center[:, 1:])
        dtzz_dz_face[:, 1:-1] = 0.5 * (dtzz_dz_center[:, 0:-1] + dtzz_dz_center[:, 1:])

        dtxz_dx_face_z[:, 0] = dtxz_dx_center[:, 0]
        dtxz_dx_face_z[:, -1] = dtxz_dx_center[:, -1]
        dtzz_dz_face[:, 0] = dtzz_dz_center[:, 0]
        dtzz_dz_face[:, -1] = dtzz_dz_center[:, -1]

        # CPML memory update for vz-face derivatives (approx)
        # approximate sigma_x at centers for dtxz_dx_face_z by sampling sigma_x at centers
        sigma_x_vz = np.zeros_like(dtxz_dx_face_z)
        sigma_x_vz[:, :] = sigma_x  # broadcast; shapes aligned as sigma_x is (nxp,nzp)

        sigma_z_vz = np.zeros_like(dtxz_dx_face_z)
        # approximate sigma_z at z-face by averaging adjacent center sigma_z in z
        sigma_z_vz[:, 1:-1] = 0.5 * (sigma_z[:, 0:-1] + sigma_z[:, 1:])
        sigma_z_vz[:, 0] = sigma_z[:, 0]
        sigma_z_vz[:, -1] = sigma_z[:, -1]

        bx_vz = np.exp(-sigma_x_vz * dt)
        bz_vz = np.exp(-sigma_z_vz * dt)

        psi_txz_x = psi_txz_x * bx_vz + (1.0 - bx_vz) * dtxz_dx_face_z
        psi_tzz_z = psi_tzz_z * bz_vz + (1.0 - bz_vz) * dtzz_dz_face

        eff_dtxz_dx_face_z = dtxz_dx_face_z + psi_txz_x
        eff_dtzz_dz_face = dtzz_dz_face + psi_tzz_z

        az = b * (eff_dtxz_dx_face_z + eff_dtzz_dz_face)
        vz += dt * az

        # ---------------- stresses update: tau^{n+1} = tau^{n} + dt * (lam*div v + 2 mu * strain components) -------------
        # compute divergence at centers: d(vx)/dx + d(vz)/dz
        # first compute dx4 on vx (face-based) => gives derivative at faces; average to centers
        # But we wrote dx4_center expecting center-defined fields; to get dvx/dx at centers:
        # compute d(vx)/dx at face centers (face derivative) by central differences on vx and then average to centers.
        def dx4_on_vx_faces(vx_field, dx):
            # vx_field shape (nxp+1, nzp). Compute d/dx at vx-face integer indices using 4th-order along x on the face array,
            # then average adjacent faces to get center values (nxp, nzp)
            dvx_dx_faces = np.zeros_like(vx_field)
            dvx_dx_faces[2:-2, :] = (-vx_field[4:, :] + 8.0 * vx_field[3:-1, :] - 8.0 * vx_field[1:-3, :] + vx_field[0:-4, :]) / (12.0 * dx)
            dvx_dx_faces[0, :] = (-3.0*vx_field[0,:] + 4.0*vx_field[1,:] - vx_field[2,:]) / (2.0*dx)
            dvx_dx_faces[1, :] = (-3.0*vx_field[1,:] + 4.0*vx_field[2,:] - vx_field[3,:]) / (2.0*dx)
            dvx_dx_faces[-1, :] = (3.0*vx_field[-1,:] - 4.0*vx_field[-2,:] + vx_field[-3,:]) / (2.0*dx)
            dvx_dx_faces[-2, :] = (3.0*vx_field[-2,:] - 4.0*vx_field[-3,:] + vx_field[-4,:]) / (2.0*dx)
            # average to centers
            dvx_dx_center = 0.5 * (dvx_dx_faces[0:-1, :] + dvx_dx_faces[1:, :])
            return dvx_dx_center

        def dz4_on_vz_faces(vz_field, dz):
            dvz_dz_faces = np.zeros_like(vz_field)
            dvz_dz_faces[:, 2:-2] = (-vz_field[:, 4:] + 8.0*vz_field[:, 3:-1] - 8.0*vz_field[:, 1:-3] + vz_field[:, 0:-4]) / (12.0*dz)
            dvz_dz_faces[:, 0] = (-3.0*vz_field[:,0] + 4.0*vz_field[:,1] - vz_field[:,2]) / (2.0*dz)
            dvz_dz_faces[:, 1] = (-3.0*vz_field[:,1] + 4.0*vz_field[:,2] - vz_field[:,3]) / (2.0*dz)
            dvz_dz_faces[:, -1] = (3.0*vz_field[:,-1] - 4.0*vz_field[:,-2] + vz_field[:,-3]) / (2.0*dz)
            dvz_dz_faces[:, -2] = (3.0*vz_field[:,-2] - 4.0*vz_field[:,-3] + vz_field[:,-4]) / (2.0*dz)
            dvz_dz_center = 0.5 * (dvz_dz_faces[:, 0:-1] + dvz_dz_faces[:, 1:])
            return dvz_dz_center

        dvx_dx_center = dx4_on_vx_faces(vx, dx)
        dvz_dz_center = dz4_on_vz_faces(vz, dz)
        div_v_center = dvx_dx_center + dvz_dz_center

        # shear components: d(vx)/dz and d(vz)/dx at centers
        # compute dz on vx faces then average to centers
        def dz4_on_vx_faces_avg_to_centers(vx_field, dz):
            dvx_dz_faces = np.zeros_like(vx_field)
            dvx_dz_faces[:, 2:-2] = (-vx_field[:, 4:] + 8.0*vx_field[:, 3:-1] - 8.0*vx_field[:, 1:-3] + vx_field[:, 0:-4]) / (12.0*dz)
            dvx_dz_faces[:, 0] = (-3.0*vx_field[:,0] + 4.0*vx_field[:,1] - vx_field[:,2]) / (2.0*dz)
            dvx_dz_faces[:, 1] = (-3.0*vx_field[:,1] + 4.0*vx_field[:,2] - vx_field[:,3]) / (2.0*dz)
            dvx_dz_faces[:, -1] = (3.0*vx_field[:,-1] - 4.0*vx_field[:,-2] + vx_field[:,-3]) / (2.0*dz)
            dvx_dz_faces[:, -2] = (3.0*vx_field[:,-2] - 4.0*vx_field[:,-3] + vx_field[:,-4]) / (2.0*dz)
            # average to centers along x (use 0..nxp-1)
            dvx_dz_center = 0.5*(dvx_dz_faces[0:-1, :] + dvx_dz_faces[1:, :])
            return dvx_dz_center

        def dx4_on_vz_faces_avg_to_centers(vz_field, dx):
            dvz_dx_faces = np.zeros_like(vz_field)
            dvz_dx_faces[2:-2, :] = (-vz_field[4:, :] + 8.0*vz_field[3:-1, :] - 8.0*vz_field[1:-3, :] + vz_field[0:-4, :]) / (12.0*dx)
            dvz_dx_faces[0, :] = (-3.0*vz_field[0,:] + 4.0*vz_field[1,:] - vz_field[2,:]) / (2.0*dx)
            dvz_dx_faces[1, :] = (-3.0*vz_field[1,:] + 4.0*vz_field[2,:] - vz_field[3,:]) / (2.0*dx)
            dvz_dx_faces[-1, :] = (3.0*vz_field[-1,:] - 4.0*vz_field[-2,:] + vz_field[-3,:]) / (2.0*dx)
            dvz_dx_faces[-2, :] = (3.0*vz_field[-2,:] - 4.0*vz_field[-3,:] + vz_field[-4,:]) / (2.0*dx)
            dvz_dx_center = 0.5*(dvz_dx_faces[:, 0:-1] + dvz_dx_faces[:, 1:])
            return dvz_dx_center

        dvx_dz_center = dz4_on_vx_faces_avg_to_centers(vx, dz)
        dvz_dx_center = dx4_on_vz_faces_avg_to_centers(vz, dx)
        shear_center = dvx_dz_center + dvz_dx_center

        # CPML memory for velocity derivatives (stresses use derivatives of velocities)
        # Compute sigma at centers for x and z
        bx_center = np.exp(-sigma_x * dt)
        bz_center = np.exp(-sigma_z * dt)

        psi_vx_x = psi_vx_x * bx_center + (1.0 - bx_center) * dvx_dx_center
        psi_vz_z = psi_vz_z * bz_center + (1.0 - bz_center) * dvz_dz_center
        psi_vx_z = psi_vx_z * bz_center + (1.0 - bz_center) * dvx_dz_center
        psi_vz_x = psi_vz_x * bx_center + (1.0 - bx_center) * dvz_dx_center

        eff_dvx_dx = dvx_dx_center + psi_vx_x
        eff_dvz_dz = dvz_dz_center + psi_vz_z
        eff_dvx_dz = dvx_dz_center + psi_vx_z
        eff_dvz_dx = dvz_dx_center + psi_vz_x
        eff_div_v = eff_dvx_dx + eff_dvz_dz
        eff_shear = eff_dvx_dz + eff_dvz_dx

        # Update stresses
        tau_xx += dt * (lam * eff_div_v + 2.0 * mu * eff_dvx_dx)
        tau_zz += dt * (lam * eff_div_v + 2.0 * mu * eff_dvz_dz)
        tau_xz += dt * (mu * eff_shear)

        # Inject source at stress center (sx, sz)
        tau_xx[sx, sz] += wavelet[it]
        tau_zz[sx, sz] += wavelet[it]

        # Record receivers (tau_zz at physical receiver positions)
        for ir, (rx, rz) in enumerate(rec_locs):
            rec[it, ir] = tau_zz[rx, rz]

        # Optional snapshot capture (interpolate vx to centers)
        if save_snapshot_at is not None and it == save_snapshot_at:
            vx_center = 0.5 * (vx[0:-1, :] + vx[1:, :])
            snapshot = vx_center.copy()
        else:
            snapshot = None

    # Trim outputs to physical domain (remove PML padding)
    # physical center indices range off:off+nx-1 etc. We want slices off:off+nx
    slx = slice(off, off + nx)
    slz = slice(off, off + nz)

    res = {
        'tau_xx': tau_xx[slx, slz],
        'tau_zz': tau_zz[slx, slz],
        'tau_xz': tau_xz[slx, slz],
        'vx': vx[off:off + nx + 1, slz],   # vx faces including boundaries
        'vz': vz[slx, off:off + nz + 1],   # vz faces including boundaries
        'rec': rec,
        't': t,
        'snapshot': snapshot
    }

    return res


if __name__ == '__main__':
    # Example run: small model to test
    nx, nz = 151, 151
    dx = dz = 10.0
    npml = 24
    nt = 900
    f0 = 10.0
    vp = 2500.0
    vs = 1200.0
    rho = 2200.0

    out = run_levander_cpml(nx=nx, nz=nz, dx=dx, dz=dz, npml=npml, nt=nt, f0=f0,
                            dt=None, vp=vp, vs=vs, rho=rho,
                            src_loc=(nx // 2, nz // 2),
                            rec_locs=[(i, 6) for i in range(0, nx, nx // 40)],
                            save_snapshot_at=450)

    rec = out['rec']
    t = out['t']
    plt.figure(figsize=(10, 5))
    for i in range(min(20, rec.shape[1])):
        plt.plot(t, rec[:, i] + i * 0.002)
    plt.title('Receiver traces (stacked)')
    plt.xlabel('Time [s]')
    plt.ylabel('Amplitude (offset)')
    plt.show()

    if out['snapshot'] is not None:
        plt.figure(figsize=(6, 6))
        plt.imshow(out['snapshot'].T, origin='lower', interpolation='nearest')
        plt.title('vx (interpolated to centers) snapshot')
        plt.colorbar()
        plt.show()