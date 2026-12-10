from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from nekPy.postprocessor import PostProcessor
from nekPy.utils.io import read_pkl, write_pkl
from nekPy.utils.mpitools import glmin, glmax

def post_case(path, nu=None, h=0.05, recompute=False, **kwargs):
    path = Path(path)
    if path.suffix.lower() in ('.pkl', '.pickle') and not recompute:
        dat = read_pkl(path)
        return {'X': dat['X'], 'Z': dat['Z'], 'Cf': dat['Cf'], 'Cfl':dat['Cfl'], 
                'nu': nu if nu is not None else dat.get('nu')}, path 
    
    proc = PostProcessor(path, **kwargs)
    nu = proc.get_nu() if nu is None else nu
    x, y, z = proc.get_coords()
    dudy, dwdy = proc.differentiate(['u', 'w'], ['y'])
    Cf = 2 * nu * np.sqrt(dudy**2 + dwdy**2)
    proc.add_field('Cf', Cf)
    x1, x2 = glmin(x), glmax(x)
    z1, z2 = glmin(z), glmax(z)
    # Skin-friction field
    X, _, Z, Cfi = proc.box_itp(x1, x2, 0., 0., z1, z2, h, ['Cf'])
    # Far-field skin friction
    _, _, _, Cfl = proc.box_itp(x1, x2, 0., 0., z2, z2, h, ['Cf'])
    #print(f"Interpolated to {x1}, {x2}, {z1}, {z2}")
    fields = {'X': X, 'Z': Z, 'Cf': Cfi, 'Cfl': Cfl, 'nu': nu}
    out_path =  path.parent / f"{path.stem}_Cf.pkl"
    write_pkl(fields, out_path)
    return fields, out_path


def bin2d(A, n):
    n0, n1 = (A.shape[0] // n) * n, (A.shape[1] // n) * n
    return np.nanmean(A[:n0, :n1].reshape(n0 // n, n, n1 // n, n), axis=(1, 3))

def bin1d(a, n):
    n0 = (a.size // n) * n
    return np.nanmean(a[:n0].reshape(n0 // n, n), axis=1)

def misfit(Cfpth, Cfobspth, bounds, normalize=True, res=None):

    dat  = read_pkl(Cfpth)
    dat0 = read_pkl(Cfobspth)
    
    X, Z = np.asarray(dat['X']), np.asarray(dat['Z'])
    Cf, Cfl = np.asarray(dat['Cf']), np.asarray(dat['Cfl'])
    nu = dat['nu']
    
    X0, Z0 = np.asarray(dat0['X']), np.asarray(dat0['Z'])
    Cf0, Cfl0 = np.asarray(dat0['Cf']), np.asarray(dat0['Cfl'])
    nu0 = dat0['nu']
    
    # same grid?
    if not (X.shape == X0.shape and Z.shape == Z0.shape and np.allclose(X, X0) and np.allclose(Z, Z0)):
        raise ValueError("Simulation and observed fields have different grids. "
                         "Run post_case() with identical interpolation settings and spatial domains.")
    if Cf.shape != Cf0.shape: raise ValueError("Skin-friction fields have different shapes.")
    if Cfl.size != Cf.shape[0] or Cfl0.size != Cf0.shape[0]: raise ValueError("Far-field profiles have incompatible dimensions.")
    
    # pixel binning
    if res is not None:
        h = np.mean(np.diff(X[:, 0]))
        n = max(1, int(round(res / h)))
        if n > 1:
            print("Using square binning of {n}.")
            X, Z      = bin2d(X, n),   bin2d(Z, n)
            Cf, Cf0   = bin2d(Cf, n),  bin2d(Cf0, n)
            Cfl, Cfl0 = bin1d(Cfl, n), bin1d(Cfl0, n)
        
    Cf  -= Cfl[:, None]
    Cf0 -= Cfl0[:, None]
    if normalize: Cf  /= Cfl[:, None]
    if normalize: Cf0 /= Cfl0[:, None]
        
    x1, x2 = bounds[0], bounds[1]
    z1, z2 = bounds[2], bounds[3]
    mask = ((X >= x1) & (X <= x2) & (Z >= z1) & (Z <= z2))
    
    # normalize by far field
    J = np.nanmean((Cf[mask] - Cf0[mask]) ** 2) / np.mean(Cf0[mask] ** 2)

    # plotting
    D = Cf - Cf0
    vmin, vmax = np.nanpercentile(Cf0, (1, 99))
    dmax = np.nanpercentile(np.abs(D), 99)
    fig, axs = plt.subplots(3, 1, figsize=(8, 4), sharex=True, sharey=True)
    kw = dict(shading="nearest", rasterized=True)
    im1 = axs[0].pcolormesh(X, Z, Cf0, vmin=vmin,  vmax=vmax, cmap="turbo", **kw)
    im2 = axs[1].pcolormesh(X, Z, Cf,  vmin=vmin,  vmax=vmax, cmap="turbo", **kw)
    im3 = axs[2].pcolormesh(X, Z, D,   vmin=-dmax, vmax=dmax, cmap="RdBu",  **kw)
    fig.colorbar(im1, ax=axs[0], extend="both", ticks=np.linspace(vmin, vmax, 5))
    fig.colorbar(im2, ax=axs[1], extend="both", ticks=np.linspace(vmin, vmax, 5))
    fig.colorbar(im3, ax=axs[2], extend="both", ticks=np.linspace(-dmax, dmax, 5))
    axs[0].set_title(f"Observed field (Rek={1/nu0:.0f})")
    axs[1].set_title(f"Simulated field (Rek={1/nu:.0f})")
    axs[2].set_title("Misfit")
    
    for ax in axs:
        ax.vlines([x1, x2], z1, z2, ls='--', color='k', lw=0.75)
        ax.hlines([z1, z2], x1, x2, ls='--', color='k', lw=0.75)
    
    plt.tight_layout()
    plt.savefig(Path(Cfpth).parent / 'Cf.png', dpi=500)
    plt.close()
    
    return float(J)
