from   pathlib import Path
import platform
import argparse
from   tqdm import tqdm           # type: ignore
import numpy as np
import os, glob
import src.readFiles as readFiles # type: ignore

'''
May 17, 2026
RVP

Generating text files to make contours
currently, this script can generate the following parameters:
- overlaps
- stiffness coefficient
'''

# Paths
if platform.system() == 'Darwin':
    topDir = Path("/Volumes/rahul_2TB/michels_data/2D/")
elif platform.system() == 'Linux':
    topDir = Path("/media/rahul/rahul_2TB/michels_data/2D/")
else:
    raise OSError("Unsupported OS")

# Parameters
sigmas   = np.array(['0.1', '0.2', '0.5', '1', '1.5', '2', '3', '5', '7', '10', '20', '50', '100'])
phis     = np.arange(740, 832, 2) / 1000
off      = 100
kn       = 354.37165132
override = True
intFile  = 'int_*.dat'

# Functions
def softness():
    print(f'\n[stiffness coefficient]\n')
    outPath = topDir / 'stiffness_coefficient.txt'

    with open(outPath, 'w') as f:
        for sigma in sigmas:
            phiss     = []
            stiff_phi = []

            for _, phi in enumerate(tqdm(phis, desc=f'sigma_{sigma}', unit=' phis')):
                phir    = f'{phi:.3f}'
                workDir = topDir / f'sigma_{sigma}/phi_{phir}'

                if not workDir.exists():
                    continue
                
                intPath = Path(glob.glob(f'{workDir}/{intFile}')[0])
                datPath = Path(glob.glob(f'{workDir}/data_*.dat')[0])
                ranPath = Path(glob.glob(f'{workDir}/D2N*.dat')[0])

                ranSeed = np.genfromtxt(ranPath)
                parSize = ranSeed[:, -1]
                data    = np.genfromtxt(datPath)
                intList = readFiles.interactionsList(open(intPath))

                frames    = range(off, len(intList))
                stiff_all = []

                for frame in frames:
                    p1  = intList[frame][:, 0].astype(int)
                    p2  = intList[frame][:, 1].astype(int)
                    gap = intList[frame][:, 5]
                    sr  = data[frame, 2]

                    delta   = gap * (parSize[p1] + parSize[p2]) / 2
                    overlap = delta[delta < 0]
                    stiff   = kn * np.abs(np.mean(overlap)) / (sr * 6 * np.pi)

                    stiff_all.append(stiff)

                stiff_phi.append(np.mean(stiff_all))
                phiss.append(phir)

            f.write(f'# sigma = {sigma}\n')
            f.write('\t'.join(phiss) + '\n')
            f.write('\t'.join(f'{s:.6e}' for s in stiff_phi) + '\n')
            f.write('\n\n')

    print(f'\n Written -> {outPath} \n\n')

def overlaps():
    print(f'\n[overlaps]\n')
    outPath = topDir / 'overlaps.txt'

    with open(outPath, 'w') as f:
        for sigma in sigmas:
            phiss        = []
            overlaps_phi = []

            for phi in tqdm(phis, desc=f'sigma_{sigma}', unit=' phis'):
                phir    = f'{phi:.3f}'
                workDir = topDir / f'sigma_{sigma}/phi_{phir}'

                if not workDir.exists():
                    continue

                datPath = Path(glob.glob(f'{workDir}/data_*.dat')[0])
                data    = np.genfromtxt(datPath)
                mingap  = -data[off:, 13] * 100

                overlaps_phi.append(np.mean(mingap))
                phiss.append(phir)

            # ← write OUTSIDE the phi loop (was inside — bug fixed)
            f.write(f'# sigma = {sigma}\n')
            f.write('\t'.join(phiss) + '\n')
            f.write('\t'.join(f'{o:.6e}' for o in overlaps_phi) + '\n')
            f.write('\n\n')

    print(f'\n Written -> {outPath} \n\n')

# terminal dispatcher
FUNCS = {'overlaps'  : overlaps, 'softness'  : softness}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate contour data files.')
    parser.add_argument('routine', choices=FUNCS.keys(), help='Which routine to run')
    args = parser.parse_args()
    FUNCS[args.routine]()