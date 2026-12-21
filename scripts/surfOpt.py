import time, functools, datetime
from pathlib import Path

print = functools.partial(print, flush=True)

from nekPy.utils.misc import logger
from nekPy.utils.bash import run_command, mkdir, move
from nekPy.utils.io import write_workspace
from nekPy.preprocessor import PreProcessor
from nekPy.launcher import Launcher
from nekPy.optimization import Optimization
from nekPy.optimization.objectives import post_case, misfit

config  = Path("/scratch/projects/hbi00065/3d/config/opt")
outbase = Path("/scratch/projects/hbi00065/3d/DU95W180/opt")
blfile  = config.parent / 'bl' / 'bl0DU1e6.pkl'
obsfile = Path("/scratch/projects/hbi00065/3d/DU95W180/lx75/blade/xc005/Rek2400/avg0.f00001")

truth = {'Rek': 2400., 'xc': 0.05, 'eta': 1.0}

bounds = {
    'Rek': (300., 3000.),
    #'xc' : (0.05, 0.25),
    #'eta': (0.5,  2.5),
         }

binning_resolution = None
J_bounds = [10., 60., -7.5, 7.5]

# Directory handling
identifier = 'Cf_fitting_lx1_dx'
keys = list(bounds.keys())
obs_name = f"Rek{truth['Rek']:.0f}xc{truth['xc']:.2f}" + f"eta{truth['eta']:.1f}"
out = outbase / str(len(keys)) / obs_name / '_'.join([identifier] +  keys)
mkdir(out, exist_ok=False); log = logger(out)

# simulation params
# stats
tend, t0s, tmin     = 2250., 225., 225.
tol_u, tol_r, pat   = 5e-3, 5e-2, 10

# create optimization
opt = Optimization(out, bounds=list(bounds.values()), neval=75, tol=5e-2)

def objective(x, opt, name=None):
    
    params = truth | dict(zip(keys, x))
    Rek  = float(params['Rek'])
    xloc = float(params['xc'])
    eta  = float(params['eta'])
    
    print(f"Considering new params: {params}")
    # Setup new simulation
    print(f"Setting up simulation...")
    outit = opt.outdir / (str(opt.iters) if name is None else name)
    
    pre = PreProcessor(outit, usr=config/'loc3.usr', par=config/'loc3.par', size=config/'SIZE')
    
    print(f"Generating mesh (eta={eta:.2f})...")
    pre.generate_mesh(k=1., eta=eta, 
                      Lx=75., Ly=10., Lz=20.+5.*eta, Lin=15.,
                      size_k=0.075 + (eta / 0.5) * 0.025,
                      size_x=1., size_y=1., size_z=0.75,
                      size_yk=0.15, Pw=1.325, Px=1.0175)
    
    print(F"Computing connectivity map...")
    pre.msh2nek(periodic_pairs=[(3, 4)])
    
    print(f"Setting parameters (Rek={Rek:.0f})...")
    pre.parameters.set('VELOCITY', 'viscosity', -Rek)    
    pre.parameters.set('GENERAL', 'endTime', tend)   
    pre.parameters.set('GENERAL', 'userParam02', t0s)
    pre.parameters.set('GENERAL', 'userParam04', tol_u)
    pre.parameters.set('GENERAL', 'userParam05', tol_r)
    pre.parameters.set('GENERAL', 'userParam06', tmin)   
    pre.parameters.set('GENERAL', 'userParam07', pat)   
    
    lx1 = 4 + Rek // 1001
    pre.size.set('lx1', int(lx1))
    
    print(f"Generating BCs and IC (xc={xloc:.2f})...")
    pre.generate_bc(blfile, mode='blade', loc=xloc, Lin=15.)
    pre.generate_ic(blfile, loc=xloc,     Lin=15., Lout=75.)

    # launch the sim
    nodes = 2**(lx1-2)
    print(f"Submitting simulation (lx1={lx1:.0f}) on {nodes:.0f} nodes...")
    while True:
        done_flag = outit / 'done.flag'
        done_flag.unlink(missing_ok=True)
        launcher = Launcher(outit)
        job_name = f'Rek{Rek:.0f}_xc{xloc:.2f}_eta{eta:.1f}'
        launcher.submit(slurm_script=config/'run.slurm', job_name=job_name, nodes=int(nodes))
        # Wait until Slurm job creates done.flag
        while not done_flag.exists(): time.sleep(10)
        # check if the simulation succeeded
        sim_res = outit / 'avg0.f00001'
        if sim_res.exists():
            print("Simulation done. Postprocessing...")
            break
        print("Simulation failed. Resubmitting...")

    # compute the function value
    _, sim_res_post = post_case(sim_res, verbose=False) 
    J = misfit(sim_res_post, obs_res_post, bounds=J_bounds, resolution=binning_resolution)
    
    # cleanup
    run_command('rm -rf obj/ build.log *.msh run.sh makenek.log makefile done.flag *loc30.f*', outit)
    print(f"Obtained function value: J({params})={J}")
    return J

# save current config
write_workspace(globals(), out / 'config.json')

print(datetime.datetime.now().isoformat(timespec='seconds', sep=' '))

print(f"Postprocessing observed field {obsfile}...")
_, obs_res_post = post_case(obsfile, verbose=False)
obs_res_post = move(obs_res_post, out)

print("Running optimization...")
opt.set_objective(objective)
result = opt.run()
print("Optimization done. Result:")
print(f"(x, J)=({result.x}, {result.fun})")
print(datetime.datetime.now().isoformat(timespec='seconds', sep=' '))

print("\nPerforming additional evaluations...")
print("Evaluating ground truth...")
Xtrue = [truth[key] for key in keys]
Jtrue = objective(Xtrue, opt, name="truth")
opt.add_evaluation(Xtrue, Jtrue, name="truth")

print("\nEvaluating expected optimum...")
Xpred, Jpred = opt.expected_minimum()
print(f"Projected expected minimum: (x, J)=({Xpred}, {Jpred})")
opt.add_evaluation(Xpred, Jpred, name="expected_minimum")
Jactual = objective(Xpred, opt, name="expected_minimum_eval")
opt.add_evaluation(Xpred, Jactual, name="expected_minimum_eval")
print(datetime.datetime.now().isoformat(timespec='seconds', sep=' '))


#opt = Optimization(out, algorithm='scipy', x0=287., bounds=[(250., 2500.)], method='SLSQP',  options={'eps': 50., 'maxiter': 25, 'disp': True})
