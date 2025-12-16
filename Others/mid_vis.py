import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import glob
import os

nx, nz = 400, 400
dx, dz = 5.0, 5.0
dt = 0.0008

os.makedirs('velocity_frames', exist_ok=True)

files = sorted(glob.glob("wave_pressure_*.bin"))
print(f"Found {len(files)} files")

data_frames = []
times = []

for i, f in enumerate(files):
    data = np.fromfile(f, dtype=np.float64).reshape((nz, nx))
    data_frames.append(data)
    timestep = int(f.split('_')[-1].split('.')[0])
    times.append(timestep * dt)

data_frames = np.array(data_frames)

print(f"Data shape: {data_frames.shape}")
print(f"Data range: {data_frames.min():.2e} to {data_frames.max():.2e}")
print(f"Data mean: {data_frames.mean():.2e}")
print(f"Data std: {data_frames.std():.2e}")

data_min = data_frames.min()
data_max = data_frames.max()

if abs(data_min) > abs(data_max):
    vmax = abs(data_min)
else:
    vmax = abs(data_max)

if vmax == 0:
    vmax = 1e-10
    
if data_min >= 0:
    vmin, vmax = 0, data_max
    colormap = 'hot'
elif data_max <= 0:
    vmin, vmax = data_min, 0
    colormap = 'Blues_r'
else:
    vmin, vmax = -vmax, vmax
    colormap = 'RdBu_r'

print(f"Using colormap: {colormap}, range: [{vmin:.2e}, {vmax:.2e}]")

for i, data in enumerate(data_frames):
    print(f"Saving frame {i+1}/{len(data_frames)}")
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    im = ax.imshow(data, extent=[0, nx*dx, nz*dz, 0], 
                   cmap=colormap, vmin=vmin, vmax=vmax, 
                   aspect='equal', interpolation='bilinear')
    
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Pressure (Pa)', fontsize=12)
    
    ax.set_xlabel('Distance (m)', fontsize=12)
    ax.set_ylabel('Depth (m)', fontsize=12)
    ax.set_title(f'P-SV Wave Propagation - t = {times[i]:.4f} s', fontsize=14)
    
    ax.plot(nx*dx/2, nz*dz/2, 'w*', markersize=15, markeredgecolor='k', 
            markeredgewidth=1, label='Source')
    ax.legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig(f'velocity_frames/frame_{i:04d}.png', dpi=150, bbox_inches='tight')
    plt.close()

print("Creating animation...")

fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(data_frames[0], extent=[0, nx*dx, nz*dz, 0], 
               cmap=colormap, vmin=vmin, vmax=vmax, 
               aspect='equal', interpolation='bilinear')

cbar = plt.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label('Pressure (Pa)', fontsize=12)
ax.set_xlabel('Distance (m)', fontsize=12)
ax.set_ylabel('Depth (m)', fontsize=12)
title = ax.set_title(f'P-SV Wave Propagation - t = {times[0]:.4f} s', fontsize=14)
ax.plot(nx*dx/2, nz*dz/2, 'w*', markersize=15, markeredgecolor='k', 
        markeredgewidth=1, label='Source')
ax.legend(loc='upper right')

def animate(frame):
    im.set_array(data_frames[frame])
    title.set_text(f'P-SV Wave Propagation - t = {times[frame]:.4f} s')
    return [im, title]

anim = animation.FuncAnimation(fig, animate, frames=len(data_frames), 
                              interval=200, blit=True, repeat=True)

plt.tight_layout()
anim.save('wavefield_animation.gif', writer='pillow', fps=5)
print("Animation saved as wavefield_animation.gif")

plt.show()

print(f"Saved {len(files)} frames to velocity_frames/ folder")
print("Data statistics:")
print(f"  Min value: {data_min:.2e}")
print(f"  Max value: {data_max:.2e}")
print(f"  Range: {data_max - data_min:.2e}")

if abs(data_max - data_min) < 1e-12:
    print("WARNING: Data range is very small - might be all zeros or constant values")
    print("Check if your C simulation is running correctly")