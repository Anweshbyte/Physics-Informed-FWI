import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
tf.compat.v1.disable_eager_execution()

# ------------------------------------------------------------
# 1D wave forward solver (reference data for training)
# ------------------------------------------------------------
def simulate_1d_wave(nx=201, nt=4000, c=1.0, L=1.0, T=1.0):
    dx = L / (nx - 1)
    dt = T / (nt - 1)
    CFL = c * dt / dx
    if CFL > 1.0:
        raise ValueError("CFL>1 (unstable)")
    x = np.linspace(0, L, nx)
    u = np.exp(-100 * (x - 0.5)**2)
    u_old = u.copy()
    u_new = np.zeros_like(u)
    v0 = np.zeros_like(u)
    # first step
    u_new[1:-1] = u[1:-1] + dt * v0[1:-1] + 0.5 * (c * dt / dx)**2 * (u[2:] - 2*u[1:-1] + u[:-2])
    u_old[:] = u
    u[:] = u_new
    snapshots = []
    for n in range(1, nt):
        u_new[1:-1] = (2*u[1:-1] - u_old[1:-1] + (CFL**2)*(u[2:] - 2*u[1:-1] + u[:-2]))
        u_new[0] = 0.0
        u_new[-1] = 0.0
        u_old[:] = u
        u[:] = u_new
        if n % 10 == 0:
            snapshots.append(u.copy())
    return np.array(snapshots), x, np.linspace(0, T, nt)[::10]

# run reference solver
U_snap, xgrid, tgrid = simulate_1d_wave()
X_sim, T_sim = np.meshgrid(xgrid, tgrid)
U_flat = U_snap.flatten()[:,None]
X_flat = X_sim.flatten()[:,None]
T_flat = T_sim.flatten()[:,None]

print("Reference simulation generated:", U_snap.shape)

# ------------------------------------------------------------
# PINN setup
# ------------------------------------------------------------
c = 1.0
lb = np.array([0.0, 0.0])
ub = np.array([1.0, 1.0])

N_f = 20000
X_f = lb + (ub - lb) * np.random.rand(N_f, 2)

N_ic = 256
x_ic = np.linspace(0,1,N_ic)[:,None]
t_ic = np.zeros_like(x_ic)
u_ic = np.exp(-100*(x_ic-0.5)**2)
v_ic = np.zeros_like(x_ic)

N_bc = 200
t_bc = np.linspace(0,1,N_bc)[:,None]
x_bc0 = np.zeros_like(t_bc)
x_bc1 = np.ones_like(t_bc)
u_bc = np.zeros_like(t_bc)

# ------------------------------------------------------------
# Network
# ------------------------------------------------------------
layers = [2, 50, 50, 50, 1]

def initialize_NN(layers):
    weights, biases = [], []
    for l in range(len(layers)-1):
        W = tf.Variable(tf.random.normal([layers[l], layers[l+1]],
                                         stddev=np.sqrt(2/(layers[l]+layers[l+1]))), dtype=tf.float32)
        b = tf.Variable(tf.zeros([1,layers[l+1]], dtype=tf.float32))
        weights.append(W)
        biases.append(b)
    return weights, biases

def neural_net(X, weights, biases):
    H = 2.0*(X - lb)/(ub - lb) - 1.0
    for l in range(len(weights)-1):
        H = tf.tanh(tf.add(tf.matmul(H, weights[l]), biases[l]))
    return tf.add(tf.matmul(H, weights[-1]), biases[-1])

weights, biases = initialize_NN(layers)

# ------------------------------------------------------------
# Placeholders
# ------------------------------------------------------------
x_f_tf = tf.compat.v1.placeholder(tf.float32, shape=[None,1])
t_f_tf = tf.compat.v1.placeholder(tf.float32, shape=[None,1])
x_ic_tf = tf.compat.v1.placeholder(tf.float32, shape=[None,1])
t_ic_tf = tf.compat.v1.placeholder(tf.float32, shape=[None,1])
u_ic_tf = tf.compat.v1.placeholder(tf.float32, shape=[None,1])
v_ic_tf = tf.compat.v1.placeholder(tf.float32, shape=[None,1])
x_bc_tf = tf.compat.v1.placeholder(tf.float32, shape=[None,1])
t_bc_tf = tf.compat.v1.placeholder(tf.float32, shape=[None,1])
u_bc_tf = tf.compat.v1.placeholder(tf.float32, shape=[None,1])
x_sim_tf = tf.compat.v1.placeholder(tf.float32, shape=[None,1])
t_sim_tf = tf.compat.v1.placeholder(tf.float32, shape=[None,1])
u_sim_tf = tf.compat.v1.placeholder(tf.float32, shape=[None,1])

# ------------------------------------------------------------
# Predictions
# ------------------------------------------------------------
u_pred = neural_net(tf.concat([x_f_tf,t_f_tf],1), weights, biases)
u_t = tf.gradients(u_pred, t_f_tf)[0]
u_tt = tf.gradients(u_t, t_f_tf)[0]
u_x = tf.gradients(u_pred, x_f_tf)[0]
u_xx = tf.gradients(u_x, x_f_tf)[0]
f_u = u_tt - c**2 * u_xx

# ICs and BCs
u_ic_pred = neural_net(tf.concat([x_ic_tf,t_ic_tf],1), weights, biases)
u_ic_t = tf.gradients(u_ic_pred, t_ic_tf)[0]
u_bc_pred = neural_net(tf.concat([x_bc_tf,t_bc_tf],1), weights, biases)

# Forward-solver consistency loss
u_sim_pred = neural_net(tf.concat([x_sim_tf,t_sim_tf],1), weights, biases)

# ------------------------------------------------------------
# Loss terms
# ------------------------------------------------------------
loss_f = tf.reduce_mean(tf.square(f_u))
loss_ic = tf.reduce_mean(tf.square(u_ic_pred - u_ic_tf)) + tf.reduce_mean(tf.square(u_ic_t - v_ic_tf))
loss_bc = tf.reduce_mean(tf.square(u_bc_pred - u_bc_tf))
loss_sim = tf.reduce_mean(tf.square(u_sim_pred - u_sim_tf))

λ_f, λ_ic, λ_bc, λ_sim = 1.0, 1.0, 1.0, 0.5
loss = λ_f*loss_f + λ_ic*loss_ic + λ_bc*loss_bc + λ_sim*loss_sim

optimizer = tf.compat.v1.train.AdamOptimizer(1e-3)
train_op = optimizer.minimize(loss)

# ------------------------------------------------------------
# Training
# ------------------------------------------------------------
sess = tf.compat.v1.Session()
sess.run(tf.compat.v1.global_variables_initializer())

loss_history = []

for it in range(10000):
    sess.run(train_op, {
        x_f_tf: X_f[:,0:1], t_f_tf: X_f[:,1:2],
        x_ic_tf: x_ic, t_ic_tf: t_ic,
        u_ic_tf: u_ic, v_ic_tf: v_ic,
        x_bc_tf: np.vstack([x_bc0, x_bc1]),
        t_bc_tf: np.vstack([t_bc, t_bc]),
        u_bc_tf: np.vstack([u_bc, u_bc]),
        x_sim_tf: X_flat, t_sim_tf: T_flat, u_sim_tf: U_flat
    })
    if it % 200 == 0:
        l_total, lf, lic, lbc, lsim = sess.run(
            [loss, loss_f, loss_ic, loss_bc, loss_sim],
            {x_f_tf: X_f[:,0:1], t_f_tf: X_f[:,1:2],
             x_ic_tf: x_ic, t_ic_tf: t_ic, u_ic_tf: u_ic, v_ic_tf: v_ic,
             x_bc_tf: np.vstack([x_bc0, x_bc1]), t_bc_tf: np.vstack([t_bc, t_bc]), u_bc_tf: np.vstack([u_bc,u_bc]),
             x_sim_tf: X_flat, t_sim_tf: T_flat, u_sim_tf: U_flat})
        loss_history.append(l_total)
        print(f"Iter {it}: Total={l_total:.3e} PDE={lf:.3e} IC={lic:.3e} BC={lbc:.3e} Sim={lsim:.3e}")

plt.figure()
plt.semilogy(loss_history)
plt.xlabel("Iteration (x200)")
plt.ylabel("Loss (log scale)")
plt.title("Total Loss with Forward-Solver Consistency")
plt.grid(True, which="both", ls="--", lw=0.5)
plt.show()

# ------------------------------------------------------------
# Prediction
# ------------------------------------------------------------
x_star = np.linspace(0,1,200)
t_star = np.linspace(0,1,200)
X_star, T_star = np.meshgrid(x_star, t_star)
u_star = sess.run(u_pred, {x_f_tf: X_star.flatten()[:,None], t_f_tf: T_star.flatten()[:,None]})
U_pred = u_star.reshape(X_star.shape)

plt.figure(figsize=(7,4))
plt.pcolormesh(X_star, T_star, U_pred, shading='auto')
plt.xlabel("x")
plt.ylabel("t")
plt.title("PINN Prediction of 1D Wavefield (with Simulation Loss)")
plt.colorbar(label="u")
plt.show()