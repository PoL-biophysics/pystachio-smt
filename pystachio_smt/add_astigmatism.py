"""Approximate astigmatism in an intensity PSF; requires NumPy and SciPy."""
import numpy as np
from scipy.ndimage import affine_transform
import matplotlib.pyplot as plt

def add_astigmatism(PSF, voxel_side=50, a=250, d=250):
    z_slices = (np.arange(len(PSF)) - (len(PSF) - 1) / 2) * voxel_side
    result = []

    for z, image in zip(z_slices, PSF):
        sx = np.hypot(d, z - a) / np.hypot(d, z)
        sy = np.hypot(d, z + a) / np.hypot(d, z)
        matrix = np.diag([1 / sy, 1 / sx])

        image = np.pad(image.astype(float), 10)
        centre = (np.array(image.shape) - 1) / 2

        warped = affine_transform(
            image, matrix, offset=centre - matrix @ centre,
            order=1, mode="constant", cval=0,
        )
        if warped.sum() > 0:
            warped *= image.sum() / warped.sum()

        result.append(warped)
        
    return np.asarray(result, dtype=np.float32)

psf = np.load('3d_psf.npy')
psf_  = add_astigmatism(psf)

fig, axes = plt.subplots(1, 2)
axes[0].imshow(psf_[3,:,:], cmap="hot")
axes[1].imshow(psf_[18,:,:], cmap="hot")
plt.show()
