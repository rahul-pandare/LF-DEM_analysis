from   pathlib import Path
import platform
from   tqdm import tqdm           # type: ignore
import numpy as np                # type: ignore
import os, glob, argparse
import src.readFiles as readFiles # type: ignore

'''
April 29, 2026
RVP

This script computes the angular velocity correlation function w(r, theta) for different populations of particle pairs:
1. allparticles : All pairs of particles.
2. rigidpairs   : Pairs of rigid particles as identifies by the pebble game.
3. nonrigidpairs: Pairs of particles that do not belong to the rigid clusters.  

USE: from CLI, run as:
python angularVelocityCorrelations.py allparticles
python angularVelocityCorrelations.py rigidpairs
python angularVelocityCorrelations.py nonrigidpairs
python angularVelocityCorrelations.py all # to run all three computations sequentially.
'''

# Paths
if platform.system() == 'Darwin':  # macOS
    topDir = Path("/Volumes/rahul_2TB/michels_data/2D/")
elif platform.system() == 'Linux':
    topDir = Path("/media/rahul/rahul_2TB/michels_data/2D/")
else:
    raise OSError("Unsupported OS")

# Parameters
# phi      = [0.740, 0.742, 0.744, 0.746, 0.748, 0.750, 0.752, 0.754, 0.756, 0.758, 0.760, 
#             0.762, 0.764, 0.766, 0.768, 0.770, 0.772, 0.774, 0.776, 0.778, 0.780]
phi      = [0.752, 0.754, 0.756, 0.758, 0.760]
stress   = ['100']
off      = 100
override = True # To recompute and overwrite if the correlation file already exists. Set to False to skip existing files.

# Shared functions for loading data, binning, and writing output.
def _load_data(workDir):
    ranSeedFile  = glob.glob(f'{workDir}/D2N*.dat')[0]
    datFile      = glob.glob(f'{workDir}/data_*')[0]
    parFile      = glob.glob(f'{workDir}/par_*')[0]
    datdata      = np.genfromtxt(datFile)
    srate        = datdata[:, 2]
    minGap       = datdata[:, 13]
    particleSize = np.genfromtxt(ranSeedFile, skip_header=2, usecols=-1)
    parList      = readFiles.readParFile(open(parFile))
    npp = int(np.genfromtxt(datFile, skip_header = 1, max_rows=1, comments='_')[2])
    lx  = np.genfromtxt(datFile, skip_header = 3, max_rows=1, comments='_')[2]
    lz  = np.genfromtxt(datFile, skip_header = 5, max_rows=1, comments='_')[2]
    return parList, srate, particleSize, minGap, npp, lx, lz


def _get_bins(particleSize, minGap, lx, lz):
    dtheta   = 12 * np.pi / 180
    dr       = 0.5
    rmin     = np.min(particleSize) + np.min(minGap)
    rmax     = np.max([lx, lz]) / 2.
    rbin     = np.arange(rmin, rmax + dr, dr)
    thetabin = np.arange(-np.pi, np.pi + dtheta, dtheta)
    return rbin, thetabin, dr, dtheta


def _write_output(workDir, outFile, wcorr, rbin, thetabin):
    with open(f'{workDir}/{outFile}', 'w') as f:
        f.write('# r bins\n')
        f.write(' '.join(map(str, rbin)) + '\n\n')
        f.write('# theta bins\n')
        f.write(' '.join(map(str, thetabin)) + '\n\n')
        f.write('\n'.join(' '.join(map(str, row)) for row in wcorr) + '\n')
    print(f'Written: {workDir}/{outFile}')


# compute loop
def _compute(sigma, phir, parList, srate, rigClusterIDs, npp, lx, lz,
             rbin, thetabin, dr, dtheta, mask_fn):

    wcorr = np.zeros((len(rbin), len(thetabin)))
    SSi   = range(off, len(parList))

    for frame in tqdm(SSi, desc=f"Stress: {sigma}, phi: {phir}", leave=True, total=len(SSi)):
        mat = parList[frame]
        xp, zp = mat[:, 2], mat[:, 3]
        w  = mat[:, 8] / srate[frame]
        w -= np.mean(w)

        xmat, zmat = np.outer(xp, np.ones(npp)), np.outer(zp, np.ones(npp))
        dxij = xmat.T - xmat
        dzij = zmat.T - zmat

        dxij[dzij >  lz/2.] -= srate[frame] * lx
        dxij[dzij < -lz/2.] += srate[frame] * lx
        dxij[dxij >  lx/2.] -= lx;  dxij[dxij < -lx/2.] += lx
        dzij[dzij >  lz/2.] -= lz;  dzij[dzij < -lz/2.] += lz

        dij = np.sqrt(dxij**2 + dzij**2)
        tij = np.arctan2(dzij, dxij)
        wij = np.outer(w, w)
        np.fill_diagonal(wij, 0)

        rigBool = np.zeros(npp, dtype=bool)
        rigBool[rigClusterIDs[frame]] = True
        rigMat = np.outer(rigBool, rigBool)

        for ij, r in enumerate(rbin[:-1]):
            condr      = (dij >= r) & (dij < r + dr)
            pair_mask  = mask_fn(condr, rigMat)   
            theta_surf = (dtheta / 2) * (2 * r * dr + dr**2)
            for ik, theta in enumerate(thetabin[:-1]):
                condt = (tij[pair_mask] >= theta) & (tij[pair_mask] < theta + dtheta)
                wcorr[ij, ik] += np.sum(wij[pair_mask][condt]) / theta_surf

    wcorr /= len(SSi)
    wcorr /= np.mean(wcorr)
    return wcorr


## Functions for different populations considered in the correlation.

def allparticles():
    print(f'\n[allparticles]\n')
    outFile = 'angVel_Corr_allParticles.txt'
    for sigma in stress:
        for phik in phi:
            phir    = f'{phik:.3f}'
            workDir = f'{topDir}/sigma_{sigma}/phi_{phir}/'
            if not os.path.exists(workDir): print(f'Not found: {workDir}'); continue
            if not override and os.path.exists(f'{workDir}/{outFile}'): continue

            parList, srate, particleSize, minGap, npp, lx, lz = _load_data(workDir)
            rbin, thetabin, dr, dtheta = _get_bins(particleSize, minGap, lx, lz)
            rigFile       = open(glob.glob(f'{workDir}/rig_*.dat')[0])
            rigClusterIDs = readFiles.rigListFlat(rigFile)

            #print(f'[allparticles] phi={phik}, sigma={sigma}')
            wcorr = _compute(sigma, phir, parList, srate, rigClusterIDs, npp, lx, lz,
                             rbin, thetabin, dr, dtheta,
                             mask_fn = lambda condr, rigMat: condr)
            _write_output(workDir, outFile, wcorr, rbin, thetabin)


def rigidpairs():
    print(f'\n[rigidpairs]\n')
    outFile = 'angVel_Corr_rigidpairs.txt'
    for sigma in stress:
        for phik in phi:
            phir    = f'{phik:.3f}'
            workDir = f'{topDir}/sigma_{sigma}/phi_{phir}/'
            if not os.path.exists(workDir): print(f'Not found: {workDir}'); continue
            if not override and os.path.exists(f'{workDir}/{outFile}'): continue

            parList, srate, particleSize, minGap, npp, lx, lz = _load_data(workDir)
            rbin, thetabin, dr, dtheta = _get_bins(particleSize, minGap, lx, lz)
            rigFile       = open(glob.glob(f'{workDir}/rig_*.dat')[0])
            rigClusterIDs = readFiles.rigListFlat(rigFile)

            #print(f'[rigidpairs] phi={phik}, sigma={sigma}')
            wcorr = _compute(sigma, phir, parList, srate, rigClusterIDs, npp, lx, lz,
                             rbin, thetabin, dr, dtheta,
                             mask_fn = lambda condr, rigMat: condr & rigMat)
            _write_output(workDir, outFile, wcorr, rbin, thetabin)


def nonrigidpairs():
    print(f'\n[nonrigidpairs]\n')
    outFile = 'angVel_Corr_nonrigidpairs.txt'
    for sigma in stress:
        for phik in phi:
            phir    = f'{phik:.3f}'
            workDir = f'{topDir}/sigma_{sigma}/phi_{phir}/'
            if not os.path.exists(workDir): print(f'Not found: {workDir}'); continue
            if not override and os.path.exists(f'{workDir}/{outFile}'): continue

            parList, srate, particleSize, minGap, npp, lx, lz = _load_data(workDir)
            rbin, thetabin, dr, dtheta = _get_bins(particleSize, minGap, lx, lz)
            rigFile       = open(glob.glob(f'{workDir}/rig_*.dat')[0])
            rigClusterIDs = readFiles.rigListFlat(rigFile)

            #print(f'[nonrigidpairs] phi={phik}, sigma={sigma}')
            wcorr = _compute(sigma, phir, parList, srate, rigClusterIDs, npp, lx, lz,
                             rbin, thetabin, dr, dtheta,
                             mask_fn=lambda condr, rigMat: condr & ~rigMat)
            _write_output(workDir, outFile, wcorr, rbin, thetabin)

# TERMINAL DISPATCHER
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Angular velocity correlations')
    parser.add_argument('mode', choices=['allparticles', 'rigidpairs', 'nonrigidpairs', 'all'],
                        help='Which correlation to compute')
    args = parser.parse_args()

    if   args.mode == 'allparticles':   allparticles()
    elif args.mode == 'rigidpairs':     rigidpairs()
    elif args.mode == 'nonrigidpairs':  nonrigidpairs()
    elif args.mode == 'all':
        allparticles(); rigidpairs(); nonrigidpairs()