import numpy         as np # type: ignore
import src.readFiles as readFiles # type: ignore
import os
import glob
from tqdm    import tqdm # type: ignore
from pathlib import Path
import platform

"""
November 18, 2024 : Initial version
June      9, 2026 : Added readFiles plugin to read the rig_*.dat files
RVP

This script is used to calculate rigidity persistence in dense suspensions using auto correlation function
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
rigPersFile = "rigPers.txt"
override    = False
#ntaus      = 10*100 # upto 10 strain units

dirIdx = 2 #[0, 1, 2]

for k, phii in enumerate(phis[dirIdx]):
    suffs   = [f'phi_{phii}/', f'phi_{phii}/ar_1.4/Vr_0.5/run_1/', f'phi_{phii}/ar_1.4/Vr_0.5/run_2/',]
    workDir = f'{topDirs[dirIdx]}/{suffs[dirIdx]}'
        
    if os.path.exists(f'{workDir}/F_rig.txt'):
        #if not os.path.exists(f'{workDir}/{rigPersFile}'):
        if (not os.path.exists(f'{workDir}/{rigPersFile}')) or override:
            #print(f'\n >>>   Operating on - {dirOl[dirIdx]}% overlap; phi: {phii}\n   ')
            rigFile    = open(glob.glob(f'{workDir}/rig_*.dat')[0])
            matches    = glob.glob(f'{workDir}/D2N*.dat') or glob.glob(f'{workDir}/random_seed.dat')
            seedPath   = Path(matches[0]) if matches else None
            ranSeed    = np.genfromtxt(open(seedPath))
            npp        = np.shape(ranSeed)[0]
            clusterIDs = readFiles.rigListFlat(rigFile)
            nFrames    = len(clusterIDs)
            rigMatrix  = np.zeros((nFrames, npp), dtype=bool)
            ntaus      = len(clusterIDs[off:])

            for ii,samplelist in enumerate(clusterIDs):
                if not np.isnan(samplelist)[0]:
                    rigMatrix[ii][samplelist] = True
            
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
            #print(f'Done - phi_{phir}/ar_{arj}/vr_{vrl}/run_{m+1}')
        else:
            print(f'  >>> Rigidity persistance file already exists - {dirOl[dirIdx]} % overlap; phi: {phii}')