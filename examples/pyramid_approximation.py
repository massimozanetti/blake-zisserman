
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from blakezisserman import BlakeZisserman2D



######################################################################################################################
# Directory setup, surface construction and reproducibility.
######################################################################################################################

# Set domain parameters (lengths in units)
width = 720.             # Domain width
height = 380.            # Domain height
unit_points = 1          # Number of discretization points (pixels) per unit

# Set full pyramid construction parameters (it rises from the ground, without jump)
center_1 = (190., 190.)  # Apex position (x, y)
half_side_1 = 150.       # Half side of the square base
slope_1 = 2.             # Height increase per unit towards the apex

# Set truncated pyramid construction parameters (it rises from the ground with a jump at its base)
center_2 = (530., 190.) # Apex position (x, y)
half_side_2 = 150.      # Half side of the square base
slope_2 = 2.5           # Height increase per unit towards the apex
jump_2 = 20.0           # Height of the jump at the base
top_2 = 200.0           # Truncation height (flat top)

noise_std = 2.0        # Gaussian noise standard deviation

# Set random generator for gaussian noise reproducibility
rng = np.random.default_rng(seed=30587)

######################################################################################################################
# DO NOT EDIT BELOW



# Set output directory and files
output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "pyramid")
figure_plot_fname = "pyramid.png"
os.makedirs(output_dir, exist_ok=True)



### Generate a surface with a full and a truncated pyramid on flat ground, and add white gaussian noise to it.



# Pixel grid: coordinates in units of the pixel centers
cols = int(width*unit_points)
rows = int(height*unit_points)
x = (np.arange(cols) + 0.5) / unit_points
y = (np.arange(rows) + 0.5) / unit_points
x, y = np.meshgrid(x, y)

def pyramid(center, half_side, jump, slope, top=np.inf):
    """Square-based pyramid: height jump at the base edge, rising with the given slope, flattened above top."""
    d = np.maximum(np.abs(x - center[0]), np.abs(y - center[1]))     # square distance from the apex
    height = np.minimum(jump + slope*(half_side - d), top)
    return np.where(d <= half_side, height, 0.0)

# Ideal surface: full pyramid (no jump) and truncated pyramid (jump at the base)
f = pyramid(center_1, half_side_1, 0.0, slope_1) + pyramid(center_2, half_side_2, jump_2, slope_2, top_2)

# Add gaussian white noise
noise = rng.normal(0, noise_std, f.shape)
g = f + noise



### Compute Blake-Zisserman surface approximation.



# Load surface values into a Blake-Zisserman 2-dimensional model
bz2d = BlakeZisserman2D(values=g)

# Set the model parameters
mu    = 0.5
alpha = 2.
beta  = 1.
delta = 30.

# Minimize BZ functional (omit convergence flag and functional output)
u, s, z, _, _ = bz2d.solve(mu, alpha, beta, delta, epsilon=1e-2, fun_rtol=1e-7, log_level='INFO')
u = u[:, :, 0]



### Plot the results.



print(f'Saving plots in: {output_dir}')

# Common color range for the surface values
vmin, vmax = f.min() - 10, f.max() + 10

fig = plt.figure(figsize=(18, 9), layout='constrained')

# Surfaces in 3d
for k, (surface, title) in enumerate([
    (f, r'Ideal surface: $f$'),
    (g, r'Noisy surface: $g = f + \mathcal{N}(0, \sigma)$'),
    (u, f'Approx surface $u$: δ={delta:g}, α={alpha:g}, β={beta:g}, μ={mu:g}'),
]):
    ax = fig.add_subplot(2, 3, k + 1, projection='3d')
    ax.plot_surface(x, y, surface, cmap='viridis', vmin=vmin, vmax=vmax, rstride=2, cstride=2, linewidth=0)
    ax.set_zlim(vmin, vmax)
    ax.view_init(elev=35, azim=-60)
    ax.set(xlabel="x", ylabel="y")
    #ax.set_title(title)
    ax.legend(handles=[Patch(color=plt.cm.viridis(0.6), label=title)], loc='upper right', bbox_to_anchor=(1.0, 0.9))

# Approximation and discontinuity maps
for k, (image, title, limits) in enumerate([
    (u, 'Approx surface: u',             (vmin, vmax)),
    (s, 'Discontinuity: s',              (0, 1)),
    (z, 'Gradient discontinuity: z',     (0, 1)),
]):
    ax = fig.add_subplot(2, 3, k + 4)
    im = ax.imshow(image, vmin=limits[0], vmax=limits[1], extent=(0, width, height, 0))
    #ax.set(xlabel="x", ylabel="y")
    ax.set_title(title)
    cax = ax.inset_axes([1.03, 0.0, 0.04, 1.0])     # colorbar as tall as the image, just to its right
    fig.colorbar(im, cax=cax)

fig.suptitle('Approximation of pyramidal surfaces', fontsize=16)
# Save summary plot figure
fig.savefig(os.path.join(output_dir, figure_plot_fname), dpi=200, bbox_inches='tight')
plt.close(fig)

print('Done.')