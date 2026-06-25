## computing relaxation time of overlaping particles

from   pathlib import Path
import platform
from   tqdm import tqdm           # type: ignore
import numpy as np                # type: ignore
import os, glob, argparse
import src.readFiles as readFiles # type: ignore

'''
May 5, 2026
RVP

'''

# Paths
if platform.system() == 'Darwin':  # macOS
    topDir = Path("/Volumes/rahul_2TB/michels_data/2D/")
elif platform.system() == 'Linux':
    topDir = Path("/media/rahul/rahul_2TB/michels_data/2D/")
else:
    raise OSError("Unsupported OS")

sigmas  = np.array(['0.5', '1', '1.5', '2', '3', '5', '7', '10', '20', '50', '100'])
#maxPhis = np.array([830, 830, 824, 818, 808, 798, 794, 792, 786, 784, 780]) / 1000
phis    = np.arange(740, 832, 2) / 1000
off     = 100
kn      = 354.37165132
intFile = 'int_*.dat'
outPath = Path(f'{topDir}/stiffness_coefficient.txt')

with open(outPath, 'w') as f:
    for sigma in sigmas:
        phiss     = []
        stiff_phi = []
        for idx, phi in enumerate(phis):
            phir    = '{:.3f}'.format(phi)
            workDir = Path(f'{topDir}/sigma_{sigma}/phi_{phir}')
            if os.path.exists(workDir):
                intPath = Path(glob.glob(f'{workDir}/{intFile}')[0])  
                datPath = Path(glob.glob(f'{workDir}/data_*.dat')[0])
                ranPath = Path(glob.glob(f'{workDir}/D2N*.dat')[0])
                ranSeed = np.genfromtxt(open(ranPath))  
                parSize = ranSeed[:, -1]
                data    = np.genfromtxt(open(datPath))
                intList = readFiles.interactionsList(open(intPath))

                frames    = range(off, len(intList))
                stiff_all = []

                for frame in tqdm(frames, desc=f'sigma_{sigma}, phi_{phir}', unit=' frames'):
                    p1  = intList[frame][:, 0].astype(int)  
                    p2  = intList[frame][:, 1].astype(int)  
                    gap = intList[frame][:, 2]          
                    sr  = data[frame, 2]

                    delta   = gap * (parSize[p1] + parSize[p2]) / 2
                    overlap = delta[delta < 0]
                    stiff   = kn * np.abs(np.mean(overlap)) / (sr * 6 * np.pi * 1**2 * 1)               

                    stiff_all.append(stiff)        

                stiff_phi.append(np.mean(stiff_all))
                phiss.append(phir)

        #stiff_phi -= np.mean(stiff_phi)  # Centering the stiffness values around zero
        f.write(f'# sigma = {sigma}\n')
        f.write('\t'.join(f'{phi}' for phi in phiss) + '\n')
        f.write('\t'.join(f'{stiff:.6e}' for stiff in stiff_phi) + '\n')
        f.write('\n\n')