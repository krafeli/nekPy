from pathlib import Path
from natsort import natsorted
from decimal import Decimal

from nekPy.launcher import Launcher
from nekPy.preprocessor import PreProcessor

base   = Path('/scratch/projects/hbi00065/2d/DWG')
config = base / 'config'

bl = config / 'bl' / 'bl5DW4e6.pkl'
slurm = config / 'run_clx.slurm'

Res = [1e6, 2e6]
aoas = [5.]

Lx1   = [8, 10]
Nodes = [24, 48]

partition = 'cpu-clx'
time = '12:00:00'
account = 'hbi00065'

for i, Re in enumerate(Res):
    for j, aoa in enumerate(aoas):
        Re_str = f'{Re:.0e}'.replace('e+0', 'e').replace('e+', 'e')
        out = base / f"aoa{aoa:.0f}"/ f"Re{Re_str}"
        
        job_name = f'glob_{Re_str}_{aoa:.0f}'
        
        lx1, nodes = Lx1[i], Nodes[i]
        print(f'\nBuilding and submitting {job_name}')
        print(f'Re={Re:.0e}')
        print(f'aoa={aoa:.2f}')
        print(f'lx1={lx1}')
        print(f'nodes={nodes}')
        print(f'out={out}\n')
        
        preproc = PreProcessor(out, 
                            name='blade2', 
                            usr=config / f'blade2.usr', 
                            par=config / f'blade2.par',
                            size=config / 'SIZE', 
                            re2=config / f'blade2.re2', 
                            ma2=config / f'blade2.ma2',
                           )

        preproc.parameters.set('GENERAL', 'startFrom',      0.0)
        preproc.parameters.set('GENERAL', 'writeInterval',  0.5)
        preproc.parameters.set('GENERAL', 'userParam02',    2.5)
        preproc.parameters.set('GENERAL', 'userParam06',    0.0)
        
        preproc.parameters.set('GENERAL', 'userParam10',    float(aoa))
        preproc.parameters.set('VELOCITY', 'viscosity',     -Re)   # set Re
                
        # SIZE parameters
        preproc.size.set('lx1', lx1)

        launcher = Launcher(out)
        launcher.submit(slurm_script=slurm, job_name=job_name, nodes=nodes, partition=partition, time=time, account=account)