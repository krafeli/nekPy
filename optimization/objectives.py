from pathlib import Path

import numpy as np
from scipy.interpolate import interpn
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
    fields = {'X': X, 'Z': Z, 'Cf': Cfi, 'Cfl': Cfl, 'nu': nu}
    # write
    stem = path.stem
    if stem.endswith('_Cf'): stem = stem[:-3]
    out_path = path.parent / f"{stem}_Cf.pkl"
    write_pkl(fields, out_path)
    return fields, out_path

def bin2d(A, n):
    m0 = A.shape[0] % n
    m1 = A.shape[1] % n
    i0, i1 = m0 // 2, m1 // 2
    A = A[i0:A.shape[0] - (m0 - i0),
          i1:A.shape[1] - (m1 - i1)]
    n0, n1 = A.shape
    return np.nanmean(A.reshape(n0 // n, n, n1 // n, n), axis=(1, 3))

def bin1d(a, n):
    m = a.size % n
    i = m // 2
    a = a[i:a.size - (m - i)]
    return np.nanmean(a.reshape(-1, n), axis=1)

def common_grid(X, Z, F, xq, zq):
    x, z = X[:, 0], Z[0, :]
    Xq, Zq = np.meshgrid(xq, zq, indexing='ij')
    points = np.column_stack([Xq.ravel(), Zq.ravel()])
    Fq = interpn((x, z), F, points, bounds_error=False).reshape(Xq.shape)
    return Xq, Zq, Fq

def misfit(Cfpth, Cfobspth, bounds, normalize=True, resolution=None):

    dat  = read_pkl(Cfpth)
    dat0 = read_pkl(Cfobspth)
    
    X, Z = np.asarray(dat['X']), np.asarray(dat['Z'])
    Cf, Cfl = np.asarray(dat['Cf']), np.asarray(dat['Cfl'])
    nu = dat['nu']
    
    X0, Z0 = np.asarray(dat0['X']), np.asarray(dat0['Z'])
    Cf0, Cfl0 = np.asarray(dat0['Cf']), np.asarray(dat0['Cfl'])
    nu0 = dat0['nu']
    
    # common grid bounds
    x1, x2, z1, z2 = bounds
    x1c = max(X[:, 0].min(), X0[:, 0].min())
    x2c = min(X[:, 0].max(), X0[:, 0].max())
    z1c = max(Z[0, :].min(), Z0[0, :].min())
    z2c = min(Z[0, :].max(), Z0[0, :].max())
    
    # pixel binning
    if resolution is not None:
        h, h0 = np.mean(np.diff(X[:, 0])), np.mean(np.diff(X0[:, 0]))
        n, n0 = max(1, int(round(resolution / h))), max(1, int(round(resolution / h0)))
        if n > 1:
            X, Z = bin2d(X, n), bin2d(Z, n)
            Cf = bin2d(Cf, n)
            Cfl = bin1d(Cfl, n)
        if n0 > 1:
            X0, Z0 = bin2d(X0, n0), bin2d(Z0, n0)
            Cf0 = bin2d(Cf0, n0)
            Cfl0 = bin1d(Cfl0, n0)

    # substract far field and normalize
    Cf  -= Cfl[:, None]
    Cf0 -= Cfl0[:, None]
    if normalize: Cf  /= Cfl[:, None]
    if normalize: Cf0 /= Cfl0[:, None]
    
    if resolution is not None:
        h = resolution
    else:
        h = max(np.mean(np.diff(X[:, 0])), np.mean(np.diff(X0[:, 0])))
    
    xc = np.linspace(x1c, x2c, int(round((x2c - x1c) / h)) + 1)
    zc = np.linspace(z1c, z2c, int(round((z2c - z1c) / h)) + 1)
    
    Xc, Zc, Cfc  = common_grid(X, Z, Cf, xc, zc)
    _, _,   Cf0c = common_grid(X0, Z0, Cf0, xc, zc)
    
    # calculate misfit inside comparison box
    mask = ((Xc >= x1) & (Xc <= x2) & (Zc >= z1) & (Zc <= z2))
    
    # normalize by far field
    J = np.nanmean((Cfc[mask] - Cf0c[mask]) ** 2) / np.nanmean(Cf0c[mask] ** 2)

    # plotting
    D = Cfc - Cf0c
    vmin, vmax = np.nanpercentile(Cf0, (1, 99))
    dmax = np.nanpercentile(np.abs(D), 99)
    fig, axs = plt.subplots(3, 1, figsize=(8, 4), sharex=True, sharey=True)
    kw = dict(shading="nearest", rasterized=True)
    im1 = axs[0].pcolormesh(X0, Z0, Cf0, vmin=vmin,  vmax=vmax, cmap="turbo", **kw)
    im2 = axs[1].pcolormesh(X, Z, Cf,  vmin=vmin,  vmax=vmax, cmap="turbo", **kw)
    im3 = axs[2].pcolormesh(Xc, Zc, D,   vmin=-dmax, vmax=dmax, cmap="RdBu",  **kw)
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
