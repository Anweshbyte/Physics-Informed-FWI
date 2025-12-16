import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
tf.compat.v1.disable_eager_execution()

print("STARTING SIM")
c = 1.0       
lb = np.array([0.0, 0.0])   # domain lower bound (x=0, t=0)
ub = np.array([1.0, 1.0])   # domain upper bound (x=1, t=1)

N_f = 20000  # collocation points
X_f = lb + (ub - lb) * np.random.rand(N_f, 2)   # (x,t) collocation
X_f_train = lb + (ub - lb) * np.random.rand(N_f, 2)
X_f_val = np.hstack([
    np.random.rand(N_f//5,1),              
    0.8 + 0.2*np.random.rand(N_f//5,1)
])

N_ic = 256
x_ic = np.linspace(0,1,N_ic)[:,None]
t_ic = np.zeros_like(x_ic)
u_ic = np.exp(-100*(x_ic-0.5)**2)   # displacement
v_ic = np.zeros_like(x_ic)          # velocity

# ------------------------
# Neural network
# ------------------------
layers = [2, 50, 50, 50, 1]   # input: (x,t), output: u

def initialize_NN(layers):
    weights, biases = [], []
    for l in range(len(layers)-1):
        W = tf.Variable(tf.random.normal([layers[l], layers[l+1]],
                                         stddev=np.sqrt(2/(layers[l]+layers[l+1]))), dtype=tf.float32)
        b = tf.Variable(tf.zeros([1,layers[l+1]], dtype=tf.float32), dtype=tf.float32)
        weights.append(W)
        biases.append(b)
    return weights, biases

def neural_net(X, weights, biases):
    H = 2.0*(X - lb)/(ub - lb) - 1.0   # normalize inputs
    for l in range(len(weights)-1):
        H = tf.tanh(tf.add(tf.matmul(H, weights[l]), biases[l]))
    return tf.add(tf.matmul(H, weights[-1]), biases[-1])

weights, biases = initialize_NN(layers)

# ------------------------
# Placeholders
# ------------------------
x_f_tf = tf.compat.v1.placeholder(tf.float32, shape=[None,1])
t_f_tf = tf.compat.v1.placeholder(tf.float32, shape=[None,1])
x_ic_tf = tf.compat.v1.placeholder(tf.float32, shape=[None,1])
t_ic_tf = tf.compat.v1.placeholder(tf.float32, shape=[None,1])
u_ic_tf = tf.compat.v1.placeholder(tf.float32, shape=[None,1])
v_ic_tf = tf.compat.v1.placeholder(tf.float32, shape=[None,1])

# ------------------------
# Boundary condition data
# ------------------------
N_bc = 200
t_bc = np.linspace(0,1,N_bc)[:,None]
x_bc0 = np.zeros_like(t_bc)      # x=0
x_bc1 = np.ones_like(t_bc)       # x=1
u_bc = np.zeros_like(t_bc)

x_bc_tf = tf.compat.v1.placeholder(tf.float32, shape=[None,1])
t_bc_tf = tf.compat.v1.placeholder(tf.float32, shape=[None,1])
u_bc_tf = tf.compat.v1.placeholder(tf.float32, shape=[None,1])

u_bc_pred = neural_net(tf.concat([x_bc_tf,t_bc_tf],1), weights, biases)

# ------------------------
# Network outputs
# ------------------------
u_pred = neural_net(tf.concat([x_f_tf,t_f_tf],1), weights, biases)

# PDE residual
u_t = tf.gradients(u_pred, t_f_tf)[0]
u_tt = tf.gradients(u_t, t_f_tf)[0]
u_x = tf.gradients(u_pred, x_f_tf)[0]
u_xx = tf.gradients(u_x, x_f_tf)[0]

f_u = u_tt - c**2 * u_xx

# IC prediction
u_ic_pred = neural_net(tf.concat([x_ic_tf,t_ic_tf],1), weights, biases)
u_ic_t = tf.gradients(u_ic_pred, t_ic_tf)[0]

# ------------------------
# Loss
# ------------------------
loss_f = tf.reduce_mean(tf.square(f_u))
loss_ic = tf.reduce_mean(tf.square(u_ic_pred - u_ic_tf)) + tf.reduce_mean(tf.square(u_ic_t - v_ic_tf))
loss_bc = tf.reduce_mean(tf.square(u_bc_pred - u_bc_tf))
loss = loss_f + loss_ic + loss_bc

# Optimizer
optimizer = tf.compat.v1.train.AdamOptimizer(1e-3)
train_op = optimizer.minimize(loss)

loss_history = []
val_loss_history = []

sess = tf.compat.v1.Session()
sess.run(tf.compat.v1.global_variables_initializer())

for it in range(40000):
    sess.run(train_op, {
        x_f_tf: X_f_train[:,0:1], t_f_tf: X_f_train[:,1:2],
        x_ic_tf: x_ic, t_ic_tf: t_ic,
        u_ic_tf: u_ic, v_ic_tf: v_ic,
        x_bc_tf: np.vstack([x_bc0, x_bc1]),
        t_bc_tf: np.vstack([t_bc, t_bc]),
        u_bc_tf: np.vstack([u_bc, u_bc])
    })

    if it % 100 == 0:
        loss_value, lf, lic, lbc = sess.run([loss, loss_f, loss_ic, loss_bc], {
            x_f_tf: X_f[:,0:1], t_f_tf: X_f[:,1:2],
            x_ic_tf: x_ic, t_ic_tf: t_ic,
            u_ic_tf: u_ic, v_ic_tf: v_ic,
            x_bc_tf: np.vstack([x_bc0, x_bc1]),
            t_bc_tf: np.vstack([t_bc, t_bc]),
            u_bc_tf: np.vstack([u_bc, u_bc])
        })

        # Compute total validation loss (f + ic + bc, but using val collocation points)
        val_loss = sess.run(loss, {
            x_f_tf: X_f_val[:,0:1], t_f_tf: X_f_val[:,1:2],
            x_ic_tf: x_ic, t_ic_tf: t_ic,
            u_ic_tf: u_ic, v_ic_tf: v_ic,
            x_bc_tf: np.vstack([x_bc0, x_bc1]),
            t_bc_tf: np.vstack([t_bc, t_bc]),
            u_bc_tf: np.vstack([u_bc, u_bc])
        })

        loss_history.append(loss_value)
        val_loss_history.append(val_loss)

plt.figure(figsize=(8,5))
plt.semilogy(loss_history, label='Training Loss')
plt.semilogy(val_loss_history, label='Validation Loss')
plt.xlabel("Training step (x100 iterations)")
plt.ylabel("Loss (log scale)")
plt.title("PINN Total Loss (Train vs Validation)")
plt.legend()
plt.grid(True, which="both", ls="--", lw=0.5)
plt.show()

# ------------------------
# Prediction grid
# ------------------------
x_star = np.linspace(0,1,200)
t_star = np.linspace(0,1,200)
X_star, T_star = np.meshgrid(x_star, t_star)
u_star = sess.run(u_pred, {
    x_f_tf: X_star.flatten()[:,None], 
    t_f_tf: T_star.flatten()[:,None]
})
U = u_star.reshape(X_star.shape)

import matplotlib.animation as animation

# Prepare grid for animation
x_line = np.linspace(0,1,200)[:,None]
t_vals = np.linspace(0,1,200)

fig, ax = plt.subplots(figsize=(7,4))
line, = ax.plot([], [], lw=2)
ax.set_xlim(0,1)
ax.set_ylim(-1.2, 1.2)
ax.set_xlabel("x")
ax.set_ylabel("Displacement u(x,t)")
ax.set_title("1D Wave Propagation (PINN)")
ax.grid(True)

def init():
    line.set_data([], [])
    return line,

def animate(i):
    t_line = np.full_like(x_line, t_vals[i])
    u_line = sess.run(u_pred, {x_f_tf: x_line, t_f_tf: t_line})
    line.set_data(x_line, u_line)
    ax.set_title(f"1D Wave Propagation (t={t_vals[i]:.2f})")
    return line,

ani = animation.FuncAnimation(fig, animate, init_func=init,
                              frames=len(t_vals), interval=50, blit=True)

plt.show()