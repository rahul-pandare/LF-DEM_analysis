import numpy as np #type: ignore
import os
import glob
from tqdm    import tqdm # type: ignore
from pathlib import Path
import platform

"""
November 18, 2024
RVP

This script generates rigidity persistence data for a random configuration of rigid particles in space and time.
The purpose of this script is to empasize the existance of a correlation observed in the actual simulation data.
"""
# directory
if platform.system() == 'Darwin':  # macOS
    topDir1 = Path("/Volumes/rahul_2TB/michels_data/2D/sigma_100") # 10% overlap
    topDir2 = Path("/Volumes/rahul_2TB/rigid/mu_inf/NP_1000/")     # 1% overlap
    topDir3 = Path("/Volumes/rahul_2TB/vrigid/NP_1000/")           # 0.25% overlap
    
    figSavePath = Path("/Users/rahul/City College Dropbox/Rahul Pandare/CUNY/research/bidisperse_project/figures/stifness/")

elif platform.system() == 'Linux':
    topDir1 = Path("/media/rahul/rahul_2TB/michels_data/2D/sigma_100") # 10% overlap
    topDir2 = Path("/media/rahul/rahul_2TB/rigid/mu_inf/NP_1000/")     # 1% overlap
    topDir3 = Path("/media/rahul/rahul_2TB/vrigid/NP_1000/")           # 0.25% overlap

# \phi details
phis1 = [f"{x:.3f}" for x in np.arange(700, 790, 10) / 1000] + [f"{x}" for x in [0.748, 0.752, 0.756, 0.764]]
phis2 = [f"{0.765}"] + [f"{x:.2f}" for x in np.arange(700, 790, 10) / 1000]
phis3 = [f"{x:.2f}" for x in np.arange(700, 790, 10) / 1000] + [f"{x}" for x in [0.755, 0.765, 0.766, 0.767, 0.768, 0.769, 0.782]]

# directory details
dirOl   = ['10', '1', '0.2']
topDirs = [f'{topDir1}', f'{topDir2}', f'{topDir3}']
phis    = [phis1, phis2, phis3]
knvals  = [354.37, 3769.91, 18849.56]
off     = 100

# file names
#parFile     = 'par_*.dat'
#intFile     = 'int_*.dat'
override    = False

dirIdx = 2 #[0, 1, 2]

#topDir      = "/Volumes/rahul_2TB/high_bidispersity/new_data"
rigPersFile = "rigPers_random.txt"

for k, phii in enumerate(phis[dirIdx]):
    suffs   = [f'phi_{phii}/', f'phi_{phii}/ar_1.4/Vr_0.5/run_1/', f'phi_{phii}/ar_1.4/Vr_0.5/run_2/',]
    workDir = f'{topDirs[dirIdx]}/{suffs[dirIdx]}'
    if os.path.exists(f'{workDir}/F_rig.txt'):
        #if not os.path.exists(f'{workDir}/{rigPersFile}'):
        if (not os.path.exists(f'{workDir}/{rigPersFile}')) or override:
            #rigFile    = open(glob.glob(f'{workDir}/rig_*.dat')[0])
            matches    = glob.glob(f'{workDir}/D2N*.dat') or glob.glob(f'{workDir}/random_seed.dat')
            seedPath   = Path(matches[0]) if matches else None
            ranSeed    = np.genfromtxt(open(seedPath))
            npp        = np.shape(ranSeed)[0]
            
            dataFile  = glob.glob(f'{workDir}/data_*.dat')[0]
            data      = np.loadtxt(dataFile)
            gammat    = data[-1][1]

            mrigFile  = f'{workDir}/F_rig.txt'
            data1     = np.loadtxt(mrigFile)
            frig      = np.mean(data1[off:])/npp
            timesteps = int(gammat*100)

            Nelements          = int(timesteps * npp) # total elements in matrix
            Nones              = int(Nelements * frig)
            array_flat         = np.zeros(Nelements, dtype=bool)
            array_flat[:Nones] = True

            np.random.shuffle(array_flat)
            rigMatrix = array_flat.reshape(timesteps, npp)
            ntaus     = timesteps - off + 1 # total number of steady state timesteps
            
            ctau = []
            for tau in tqdm(range(ntaus), desc=f'{dirOl[dirIdx]} % overlap; phi: {phii}'):
                ctauNP = 0
                for NPi in range(npp):
                    uncorr = (1/(ntaus-tau)) * np.sum(rigMatrix[off:ntaus-tau, NPi])
                    corr   = 0
                    for t in range(off, ntaus-tau):
                        corr += rigMatrix[t, NPi] * rigMatrix[t+tau, NPi]
                    corr   *= 1/(ntaus-tau)
                    ctauNP += corr - uncorr**2.
                ctau.append(ctauNP/npp)
                #print(f'{tau}/{ntaus}')

            ctau_norm = [x/ctau[0] for x in ctau]   
            rigPers   = open(f'{workDir}/{rigPersFile}', "w")
            rigPers.write('Delta gamma       C' + '\n')
            for k in range(ntaus):
                rigPers.write(str(round((k)/100,2)) + '      ' +
                                    str(ctau_norm[k])       + '\n')
            rigPers.close()
        else:
            print(f'  >>> Rigidity persistance (random) file already exists - {dirOl[dirIdx]} % overlap; phi: {phii}')