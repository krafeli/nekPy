
import numpy as np
from pathlib import Path
from natsort import natsorted
from nekPy.utils.io import write_pkl
from nekPy.postprocessor import PostProcessor, rank0, print0

base = Path("/scratch/projects/hbi00065/3d/DU95W180/lx75/transition/same_pert/")
dirs = natsorted([p for p in base.rglob("Rek*") if p.is_dir()])

#dirs = [Path("/scratch/projects/hbi00065/3d/DU95W180/lx75/transition/pert/blade/xc015/Rek700")]

dirs = [
    Path("/scratch/projects/hbi00065/3d/DU95W180/lx75/transition/pert/blade/xc003/Rek600"),
    Path("/scratch/projects/hbi00065/3d/DU95W180/lx75/transition/pert/blasius/xc003/Rek600"),
    Path("/scratch/projects/hbi00065/3d/DU95W180/lx75/transition/pert/blade/xc003/Rek650"),
    Path("/scratch/projects/hbi00065/3d/DU95W180/lx75/transition/pert/blasius/xc003/Rek650")
]

nd = len(dirs)
for dir in dirs: print0(dir, flush=True)

xmn, xmx = -5., 75.
ymn, ymx =  0., 2.
zmn, zmx = -5., 5.
hx, hy, hz = 0.1, 0.05, 0.1
#hx, hy, hz = 0.2, 0.02, 0.1

t0, t1 = 300., 1150.
for ndi, dir in enumerate(dirs):
    mode = 'blade' if 'blade' in str(dir) else 'blasius'
    loc  = float(str(dir).split('xc')[-1].split('/')[0]) / 100
    print0(f"\nReading average field in {dir}", flush=True)
    ppm = PostProcessor(dir / 'avg0.f00001', dtype=np.single, verbose=False)
    elemapm = ppm.msh.elmap
    nu, Re = ppm.get_nu(), ppm.get_Re()
    um, vm, wm, pm = ppm.get_fields(['u', 'v', 'w', 'p'])
    R  = ppm.reynolds_stress()
    G = ppm.grad_u()
    
    # Production
    P = -np.einsum("ij...,ij...->...", R, G)
    ppm.add_field('P', P)
    
    # Dissipation
    S = 0.5 * (G + np.swapaxes(G, 0, 1))
    # S_ij S_ij of the mean field
    SS = np.einsum("ij...,ij...->...", S, S)
    # s0 = <S_ij S_ij>
    S2 = ppm.get_field('s0')
    # D = 2 nu ( <S_ij S_ij> - <S_ij><S_ij> )
    D = 2 * nu * (S2 - SS)
    ppm.add_field('D', D)
        
    ppm.remove_fields(['t', 'tt', 's0s0', 'pp', 's0'])
        
    xq = np.arange(xmn, xmx+hx, hx)
    yq = np.arange(ymn, ymx+hy, hy)
    zq = np.arange(zmn, zmx+hz, hz)
    Xq, Yq, Zq = np.meshgrid(xq, yq, zq, indexing='ij')
    XYZq = np.column_stack((Xq.ravel(), Yq.ravel(), Zq.ravel()))
    field_names  = ['u', 'v', 'w']
    #field_names += ['p']
    field_names += ['uu', 'vv', 'ww', 'uv', 'vw', 'uw']
    field_names += ['dudy', 'dvdx', 'dwdy']
    field_names += ['P', 'D']
    
    print0(f"Interpolation grid size {Xq.shape}", flush=True)
    print0(f"Interpolating {len(XYZq)/1e6:.2f} million points ...", flush=True)

    fitp, probes = ppm.interpolate(XYZq, field_names, shape=Xq.shape, return_probes=True, broadcast=False) 

    # far-field
    xqf = np.arange(xmn, xmx+hx, hx)
    yqf = np.arange(ymn, ymx+hy, hy)
    zqf = np.array([10.])
    Xqf, Yqf, Zqf = np.meshgrid(xqf, yqf, zqf, indexing='ij')
    XYZqf = np.column_stack((Xqf.ravel(), Yqf.ravel(), Zqf.ravel()))
    print0(f"Interpolating {len(XYZqf)/1e6:.2f} million points in far field...", flush=True)
    fitpf, _ = ppm.interpolate(XYZqf, field_names, shape=Xqf.shape, return_probes=True, broadcast=False) 

    step_fields = ['u', 'v', 'w'] + ['dudy', 'dvdx', 'dwdy']
    
    if rank0:
        res = {'X': Xq, 'Y': Yq, 'Z': Zq, 't': []}
        res['meta'] = {'Re': Re, 'nu': nu, 'mode': mode, 'loc': loc, 'origin': str(dir)}
        for name, val in zip(field_names, fitp): res[name] = val
        res['far'] = {'X': Xqf, 'Y': Yqf, 'Z': Zqf}
        for name, val in zip(field_names, fitpf): res['far'][name] = val
        
        res['steps'] = {sf: [] for sf in step_fields}
    
    case_name = list(dir.glob('*.usr'))[0].stem
    snapshots = natsorted(list(dir.glob(case_name + '0.f*')))
    n = len(snapshots)
    print0(f"Found {n} snapshots", flush=True)
    
    for ni, snapshot in enumerate(snapshots):
        pp = PostProcessor(snapshot, msh=ppm.msh, dtype=np.single, coef=ppm.coef, verbose=False)
        t = pp.get_time()
        if t >= t0 and t<= t1:
            
            print0(f"Postprocessing {snapshot.name} ({(ni+1)/n*100:.1f}%)", flush=True)
            pp.grad_u()
            fitp = pp.interpolate(XYZq, step_fields, shape=Xq.shape, probes=probes, broadcast=False) 
            if rank0:
                res['t'].append(t)
                for name, val in zip(step_fields, fitp): res['steps'][name].append(val)    
        
        else:
             print0(f"Omitting {snapshot.name} ({(ni+1)/n*100:.1f}%)", flush=True)

    if rank0:
        for key in res['steps'].keys():
            res['steps'][key] = np.array(res['steps'][key], dtype=np.single)
        res['dt'] = np.mean(np.diff(res['t']))
        res['t'] = np.array(res['t'])
        write_pkl(res, dir / 'res_full.pkl')
        print0(f"Saving output; Size: {(dir / 'res_full.pkl').stat().st_size / 1024**3:.2f} GiB")
        print0(f"{ndi+1} out of {nd} directories processed ({(ndi+1)/nd*100:.2f} %)")