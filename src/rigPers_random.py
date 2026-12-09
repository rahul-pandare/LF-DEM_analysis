import numpy as     np    # type: ignore
from   tqdm  import tqdm  # type: ignore
import os
import glob
#import sys

"""
Nov 18, 2024 : Intial version
Aug 11, 2026 : Condensed NP and ntau for loops into one; resulting 3500x faster calculations
RVP

This script generates rigidity persistence data for a random configuration of rigid particles in space and time.
The purpose of this script is to empasize the existance of a correlation observed in the actual simulation data.

USE:
python rigPers_random.py 0.71 (if execution guard used)
"""
npp     = 1000
phi     = [0.72, 0.74, 0.75, 0.76, 0.765, 0.77, 0.78, 0.785, 0.79, 0.795, 0.80]
ar      = [1.4, 2.0, 4.0] 
vr      = ['0.25']
numRuns = 1
off     = 100

topDir      = os.getcwd()
rigPersFile = "rigPers_random.txt"
override    = True

#def rigPersRand(phir):
for j, arj in enumerate(ar):
    for k, phik in enumerate(phi):
        phir = '{:.3f}'.format(phik) if len(str(phik).split('.')[1]) > 2 else '{:.2f}'.format(phik)
        for l, vrl in enumerate(vr):
            for m in range(numRuns):
                workDir = f'{topDir}/NP_{npp}/phi_{phir}/ar_{arj}/vr_{vrl}/run_{m+1}'
                if os.path.exists(f'{workDir}/F_rig.txt'):
                    if not os.path.exists(f'{workDir}/{rigPersFile}'):
                        #print(f'Operating on - phi: {phik}, ar: {arj}, vr: {vrl}')
                        dataFile  = glob.glob(f'{workDir}/data_*.dat')[0]
                        data      = np.loadtxt(dataFile)
                        gammat    = data[-1][1]

                        frigFile  = f'{workDir}/F_rig.txt'
                        data1     = np.loadtxt(frigFile)
                        frig      = np.mean(data1[off:])/npp
                        timesteps = int(gammat*100)

                        Nelements          = int(timesteps * npp) # total elements in matrix
                        Nones              = int(Nelements * frig)
                        array_flat         = np.zeros(Nelements, dtype=bool)
                        array_flat[:Nones] = True

                        np.random.shuffle(array_flat)
                        rigMatrix = array_flat.reshape(timesteps, npp)
                        ntaus     = timesteps - off # total number of steady state timesteps
                        
                        window = rigMatrix[off:]
                        ctau   = [np.mean(window * window)]
            
                        for tau in tqdm(range(1, ntaus), desc=f'phi_{phir}: ', unit='lag', leave=True, ncols=80):
                            ctau.append(np.mean(window[:-tau] * window[tau:]))

                        ctau  = np.array(ctau)
                        ctau -= frig**2
                        ctau_norm = ctau/ctau[0]
                        #ctau_norm = [x/ctau[0] for x in ctau]   
                        rigPers = open(f'{workDir}/{rigPersFile}', "w")
                        rigPers.write('Delta gamma       C' + '\n')
                        for k in range(ntaus):
                            rigPers.write(str(round((k)/100,2)) + '      ' +
                                                str(ctau_norm[k])       + '\n')
                        rigPers.close()
                        #print(f'Done - phi_{phir}/ar_{arj}/vr_{vrl}/run_{m+1}')
                    else:
                        print(f'  >>> Rigidity persistance (random) file already exists - phi_{phir}/ar_{arj}/vr_{vrl}/run_{m+1}')

# if __name__ == '__main__':
#     phir = float(sys.argv[1])
#     rigPers(phir)