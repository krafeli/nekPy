import time, functools, datetime
from pathlib import Path

print = functools.partial(print, flush=True)

from nekPy.utils.misc import logger
from nekPy.utils.bash import run_command, mkdir, move
from nekPy.utils.io import write_json
from nekPy.preprocessor import PreProcessor
from nekPy.launcher import Launcher
from nekPy.optimization import Optimization
from nekPy.optimization.objectives import post_case, misfit

config  = Path("/scratch/projects/hbi00065/3d/config/opt")
outbase = Path("/scratch/projects/hbi00065/3d/DWG/opt")
blfile  = config.parent / 'bl' / 'bl5DW4e6.pkl'
obsfile = Path("/scratch/projects/hbi00065/3d/DWG/lx75/blade/xc0125/Rek1200/avg0.f00001")

truth = {'Rek': 1200., 'xc': 0.125, 'eta': 1.0}

bounds = {
    'Rek': (300., 3000.),
    #'xc' : (0.05, 0.25),
    #'eta': (0.5,  2.5),
         }

mode = len(bounds)
keys = list(bounds.keys())
name = '_'.join(['Cf_fitting'] +  keys)

out = outbase / str(mode) / name
mkdir(out)
log = logger(out)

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
    
    pre = PreProcessor(outit, usr=config/'loc3.usr', par=config/'loc3.par', size=config/'SIZE',
                       #re2=config/'loc3.re2', 
                       #ma2=config/'loc3.ma2'
                       )
    
    print(f"Generating mesh (eta={eta:.2f})...")
    pre.generate_mesh(k=1., eta=eta, 
                      Lx=75., Ly=10., Lz=20., Lin=15.,
                      size_k = 0.075 + (eta / 0.5) * 0.025,
                      size_x = 1.10,
                      size_y = 1.00,
                      size_z = 0.75,
                      size_yk= 0.15, 
                      )
    print(F"Computing connectivity map...")
    pre.msh2nek(periodic_pairs=[(3, 4)])
    print(f"Setting parameters (Rek={Rek:.0f})...")
    pre.parameters.set('VELOCITY', 'viscosity', -Rek)
    print(f"Generating BCs and IC (xc={xloc:.2f})...")
    pre.generate_bc(blfile, mode='blade', loc=xloc, Lin=15.)
    pre.generate_ic(blfile, loc=xloc,     Lin=15., Lout=75.)
    
    # launch the sim
    print("Submitting simulation. Waiting to finish...")
    while True:
        done_flag = outit / 'done.flag'
        done_flag.unlink(missing_ok=True)
        launcher = Launcher(outit)
        launcher.submit(slurm_script=config/'run.slurm', job_name=f'Rek{Rek:.0f}_xc{xloc:.2f}_eta{eta:.1f}')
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
    J = misfit(sim_res_post, obs_res_post, bounds=[10., 60., -7.5, 7.5])
    
    # cleanup
    run_command('rm -rf obj/ build.log *.msh run.sh makenek.log makefile done.flag *loc30.f*', outit)
    print(f"Obtained function value: J({params})={J}")
    return J

print(datetime.datetime.now().isoformat(timespec='seconds', sep=' '))
write_json(truth, out / 'truth.json')

print(f"Postprocessing observed field {obsfile.name}...")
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
