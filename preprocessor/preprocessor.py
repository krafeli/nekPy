from pathlib import Path
from nekPy.preprocessor.mesh import Mesh
from nekPy.preprocessor.bc import BoundaryCondition
from nekPy.preprocessor.ic import InitialCondition
from nekPy.utils.nektools import ParFile, SizeFile, msh2nek
from nekPy.utils.bash import copy, mkdir
from nekPy.utils.io import write_json

class PreProcessor():

    def __init__(self, outdir, usr, par, size, name=None, msh=None, re2=None, ma2=None, additional_files=None, save_originals=False):

        self.outdir = Path(outdir)
        mkdir(outdir)

        self.additional_files_origin = []
        self.additional_files = []

        if additional_files is not None:
            for f in additional_files:
                        if isinstance(f, (list, tuple)):
                            src, dst_name = f
                            src = Path(src)
                            dst = self.outdir / dst_name
                        else:
                            src = Path(f)
                            dst = self.outdir / src.name

                        self.additional_files_origin.append(src)

                        print(f"Copying {str(src)}\n     to {str(dst)}")
                        copied = copy(src, dst)

                        self.additional_files.append(Path(copied))

        usr = Path(usr)
        par = Path(par)
        size = Path(size)

        self.usr_origin = usr
        self.par_origin = par
        self.size_origin = size

        self.name = name if name else usr.stem

        dusr = copy(usr, (self.outdir / self.name).with_suffix(".usr"))
        dpar = copy(par, (self.outdir / self.name).with_suffix(".par"))
        dsize = copy(size, (self.outdir / "SIZE").with_suffix(""))

        self.usrfile = dusr
        self.parfile = dpar
        self.sizefile = dsize

        self.parameters = ParFile(dpar)
        self.size = SizeFile(dsize)

        self.msh_origin = Path(msh) if msh else None
        self.re2_origin = Path(re2) if re2 else None
        self.ma2_origin = Path(ma2) if ma2 else None

        if msh:
            dmsh = copy(msh, (self.outdir / self.name).with_suffix(".msh"))
            self.msh = Mesh(mshfile=dmsh)
        else:
            self.msh = None

        if re2:
            dre2 = copy(re2, (self.outdir / self.name).with_suffix(".re2"))
            self.re2 = dre2
        else:
            self.re2 = None

        if ma2:
            dma2 = copy(ma2, (self.outdir / self.name).with_suffix(".ma2"))
            self.ma2 = dma2
        else:
            self.ma2 = None

        if save_originals:
            original_dir = self.outdir / "original_config"
            mkdir(original_dir)

            copy(self.usr_origin, original_dir / self.usr_origin.name)
            copy(self.par_origin, original_dir / self.par_origin.name)
            copy(self.size_origin, original_dir / self.size_origin.name)

            if self.msh_origin:
                copy(self.msh_origin, original_dir / self.msh_origin.name)

            if self.re2_origin:
                copy(self.re2_origin, original_dir / self.re2_origin.name)

            if self.ma2_origin:
                copy(self.ma2_origin, original_dir / self.ma2_origin.name)

            for f in self.additional_files_origin:
                copy(f, original_dir / f.name)


        self.bc = None
        self.bcstate = 0
        
        self.ic = None
        self.icstate = 0
        
        self.save_config()
        
    def __str__(self):
        return (
            f"PreProcessor:\n"
            f"  name                    = {self.name}\n"
            f"  outdir                  = {self.outdir}\n"
            f"\n"
            f"  usr_origin              = {self.usr_origin}\n"
            f"  par_origin              = {self.par_origin}\n"
            f"  size_origin             = {self.size_origin}\n"
            f"  msh_origin              = {self.msh_origin}\n"
            f"  re2_origin              = {self.re2_origin}\n"
            f"  ma2_origin              = {self.ma2_origin}\n"
            f"  additional_files_origin = {self.additional_files_origin}\n"
            f"\n"
            f"  usrfile                 = {self.usrfile}\n"
            f"  parfile                 = {self.parfile}\n"
            f"  sizefile                = {self.sizefile}\n"
            f"  msh                     = {self.msh}\n"
            f"  re2                     = {self.re2}\n"
            f"  ma2                     = {self.ma2}\n"
            f"  additional_files        = {self.additional_files}\n"
            f"\n"
            f"  bcstate                 = {self.bcstate}\n"
            f"  bc                      = {self.bc}"
        )

    def save_config(self):

        config = {
            "name": self.name,
            "outdir": str(self.outdir),

            "usr_origin": str(self.usr_origin),
            "par_origin": str(self.par_origin),
            "size_origin": str(self.size_origin),
            "msh_origin": str(self.msh_origin) if self.msh_origin is not None else None,
            "re2_origin": str(self.re2_origin) if self.re2_origin is not None else None,
            "ma2_origin": str(self.ma2_origin) if self.ma2_origin is not None else None,

            "additional_files_origin": [
                str(f) for f in self.additional_files_origin
            ],

            "usrfile": str(self.usrfile),
            "parfile": str(self.parfile),
            "sizefile": str(self.sizefile),

            "msh": str(self.msh.mshfile) if self.msh is not None else None,
            "re2": str(self.re2) if self.re2 is not None else None,
            "ma2": str(self.ma2) if self.ma2 is not None else None,

            "additional_files": [
                str(f) for f in self.additional_files
            ],

            "bcstate": self.bcstate,
            "icstate": self.icstate,
        }

        write_json(config, str(self.outdir / "preprocessor.json"))
    
    def generate_mesh(self, k, eta, Lx, Ly, Lz, size_k, size_x, size_yk, size_y, Lin=15, size_z=None, size_in=1.20, Px=None, Pw=None, Py=None, Pz=None):
        outfile = (self.outdir / f"{self.name}_{k:.2f}_{eta:.2f}.msh")
        self.msh = Mesh(outfile=outfile, k=k, eta=eta, Lx=Lx, Ly=Ly, Lz=Lz, Lin=Lin, size_k=size_k, size_x=size_x, size_yk=size_yk, size_y=size_y, size_z=size_z, size_in=size_in, Px=Px, Pw=Pw, Py=Py, Pz=Pz)
        self.msh.generate(show=False)
        self.save_config()

    def msh2nek(self, **kwargs):
        if self.msh is None:
            raise ValueError("No mesh provided")
        msh2nek(self.outdir, self.msh.mshfile.stem, self.name, **kwargs)
        self.re2 = (self.outdir / self.name).with_suffix(".re2")
        self.ma2 = (self.outdir / self.name).with_suffix(".ma2")
        self.save_config()
        
    def generate_bc(self, blfile, mode, loc, verbose=False, **kwargs):
        if self.bcstate != 0:
            raise ValueError("BC has already been generated")
        Rek = -self.parameters.get('VELOCITY', 'viscosity')
        self.bc = BoundaryCondition(blfile, mode, loc, Rek, self.outdir, **kwargs)
        self.bc.generate(verbose=verbose)
        self.bcstate = 1
        self.save_config()
        
    def generate_ic(self, blfile, loc, Lin, Lout, **kwargs):
        if self.icstate != 0:
            raise ValueError("IC has already been generated")
        Rek = -self.parameters.get('VELOCITY', 'viscosity')
        self.ic = InitialCondition(blfile, loc, Rek, Lin, Lout, outdir=self.outdir, **kwargs)
        self.ic.generate()
        self.icstate = 1
        self.save_config()