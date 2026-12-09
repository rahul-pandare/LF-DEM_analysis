import numpy         as np        # type: ignore
import src.readFiles as readFiles # type: ignore
from   tqdm          import tqdm  # type: ignore
import os
import glob
#import sys
"""
Nov 18, 2024 : Initial version
Jun  9, 2026 : Added readFiles plugin to read the rig_*.dat files
Aug 11, 2026 : Condensed NP and ntau for loops into one; resulting 3500x faster calculations
RVP

This script is used to calculate rigidity persistence in dense suspensions using auto correlation function

USE (if execution guard used):
python rigPers.py 0.71

"""
npp     = 1000
phi     = [0.72, 0.74, 0.77]
ar      = [1.4, 2.0]
vr      = ['0.75']
numRuns = 1
off     = 100

topDir      = os.getcwd()
rigPersFile = "rigPers.txt"
override    = False         # if True, file get replaced

#def rigPers(phir):
for j, arj in enumerate(ar):
    for k, phik in enumerate(phi):
        phir = '{:.3f}'.format(phik) if len(str(phik).split('.')[1]) > 2 else '{:.2f}'.format(phik)
        for l, vrl in enumerate(vr):
            for m in range(numRuns):
                workDir = f'{topDir}/NP_{npp}/phi_{phir}/ar_{arj}/vr_{vrl}/run_{m+1}'
                matches = glob.glob(f'{workDir}/rig_*.dat')
                if not matches:
                    continue
                
                if (not os.path.exists(f'{workDir}/{rigPersFile}')) or override:
                    #print(f'Operating on - phi: {phik}, ar: {arj}, vr: {vrl}')
                    rigFile = open(matches[0])
                    
                    clusterIDs = readFiles.rigListFlat(rigFile)
                    nFrames    = len(clusterIDs)
                    rigMatrix  = np.zeros((nFrames, npp), dtype=bool)
                    ntaus      = len(clusterIDs[off:])

                    for ii,samplelist in enumerate(clusterIDs):
                        if not np.isnan(samplelist)[0] and len(samplelist)>2:
                            rigMatrix[ii][samplelist] = True
                    
                    window = rigMatrix[off:]
                    ctau   = [np.mean(window * window)]
                    
                    for tau in tqdm(range(1, ntaus), desc=f'phi_{phir}: ', unit='lag', leave=True, ncols=80):
                        ctau.append(np.mean(window[:-tau] * window[tau:]))

                    ctau_norm = [x/ctau[0] for x in ctau]
                    rigPers = open(f'{workDir}/{rigPersFile}', "w")
                    rigPers.write('Delta gamma       C' + '\n')
                    for k in range(ntaus):
                        rigPers.write(str(round((k)/100,2)) + '      ' +
                                            str(ctau_norm[k])       + '\n')
                    rigPers.close()
                    #print(f'Done - phi_{phir}/ar_{arj}/vr_{vrl}/run_{m+1}')
                else:
                    print(f'  >>> Rigidity persistance file already exists - phi_{phir}/ar_{arj}/vr_{vrl}/run_{m+1}')

# execution guard if using functions
# if __name__ == '__main__':
#     phir = float(sys.argv[1])
#     rigPers(phir)