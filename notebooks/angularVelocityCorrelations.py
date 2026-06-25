from   pathlib import Path
import platform
from   tqdm import tqdm           # type: ignore
import numpy as np                # type: ignore
import os, glob, argparse
import src.readFiles as readFiles # type: ignore

'''
April 29, 2026; RVP : Initial version
June  10, 2026; RVP : Added readFiles plugin to read the rig_*.dat files

This script computes the angular velocity correlation function w(r, theta) for different populations of particle pairs:
1. allparticles : All pairs of particles.
2. rigidpairs   : Pairs of rigid particles as identifies by the pebble game.
3. nonrigidpairs: Pairs of particles that do not belong to the rigid clusters.  

USE: from CLI, run as:
python angularVelocityCorrelations.py allparticles

python angularVelocityCorrelations.py rigidpairs
python angularVelocityCorrelations.py nonrigidpairs
python angularVelocityCorrelations.py rignonrigpairs

python angularVelocityCorrelations.py kneighbor
python angularVelocityCorrelations.py nonkneighbor

python angularVelocityCorrelations.py all # to run all the above computations sequentially.
'''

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
## Directory details
phis1 = [f"{x:.3f}" for x in np.arange(700, 790, 10) / 1000] + [f"{x}" for x in [0.748, 0.752, 0.756, 0.764]]
phis2 = [f"{0.765}"] + [f"{x:.2f}" for x in np.arange(700, 790, 10) / 1000]
phis3 = [f"{x:.2f}" for x in np.arange(700, 790, 10) / 1000] + [f"{x}" for x in [0.755, 0.765, 0.766, 0.767, 0.768, 0.769, 0.782]]

# directory details
dirOl    = ['10', '1', '0.2']
topDirs  = [f'{topDir1}', f'{topDir2}', f'{topDir3}']
phis     = [phis1, phis2, phis3]
knvals   = [354.37, 3769.91, 18849.56]
off      = 100
override = False # To recompute and overwrite if the correlation file already exists. Set to False to skip if file exists.


dirIdx   = 2 #[0, 1, 2]


## NOTE: only allparticles, rigidpairs, nonrigidpairs, rignonrigpairs functiosn are retrofitted.

def allparticles():
    print(f'\n[allparticles]\n')
    wCorrFile = 'angVel_Corr_allparticles.txt'
    #wCorrFile = 'angVel_Corr_allparticles_nomean.txt'
    for _, phii in enumerate(phis[dirIdx]):
        suffs   = [f'phi_{phii}/', f'phi_{phii}/ar_1.4/Vr_0.5/run_1/', f'phi_{phii}/ar_1.4/Vr_0.5/run_2/',]
        workDir = f'{topDirs[dirIdx]}/{suffs[dirIdx]}'
        
        if (not os.path.exists(f'{workDir}/{wCorrFile}')) or override:
            #print(f'\n >>>   Operating on - {dirOl[dirIdx]}% overlap; phi: {phii}\n   ')
            #rigFile    = open(glob.glob(f'{workDir}/rig_*.dat')[0])
            matches    = glob.glob(f'{workDir}/D2N*.dat') or glob.glob(f'{workDir}/random_seed.dat')
            seedPath   = Path(matches[0]) if matches else None
            #ranSeed    = np.genfromtxt(open(seedPath))
            #npp          = np.shape(ranSeed)[0]
            #print(f'Operating on - phi: {phik}')

            #ranSeedFile = glob.glob(f'{workDir}/D2N*.dat')[0] #"random_seed.dat"
            datFile     = glob.glob(f'{workDir}/data_*')[0]
            parFile     = glob.glob(f'{workDir}/par_*')[0]
            datdata     = np.genfromtxt(datFile)
            srate       = datdata[:, 2]
            minGap      = datdata[:,13]

            # Readind particle sizes and reading parameters files into a list
            particleSize = np.genfromtxt(open(seedPath), skip_header=2, usecols=-1)
            parList      = readFiles.readParFile(open(parFile))
            
            # Box parameters
            lx  = np.genfromtxt(datFile, skip_header=3, max_rows=1, comments = '_')[2]
            lz  = np.genfromtxt(datFile, skip_header=5, max_rows=1, comments = '_')[2]

            # Bin parameters
            dtheta   = 12   # in degrees
            dr       = 0.5  # in unit length
            dtheta  *= np.pi/180  # converting to radians
            rmin     = np.min(particleSize) + np.min(minGap)
            rmax     = np.max([lx, lz])/2.
            rbin     = np.arange(rmin,   rmax + dr,      dr)
            thetabin = np.arange(-np.pi, np.pi + dtheta, dtheta)
            wcorr    = np.zeros((len(rbin), len(thetabin))) # initializing the PDF array

            #SSi  = range(off, off+100)
            SSi  = range(off, len(parList))

            for frame in tqdm(SSi, desc=f"{dirOl[dirIdx]}% overlap; phi: {phii}", leave=True, total=len(SSi)):
            #for ii, mat in enumerate(SSi):
                mat = parList[frame].copy()
                xp  = mat[:, 2].copy() # all particle x co-ordinates
                zp  = mat[:, 3].copy() # all particle z co-ordinates
                w   = mat[:, 8].copy()
                w  /= srate[frame] #angular velcoity
                w  -= np.mean(w)   #fluctuation

                # Inter-particle distances array 
                xmat, zmat = np.outer(xp, np.ones(len(xp))), np.outer(zp, np.ones(len(xp)))
                dxij, dzij = xmat.transpose() - xmat, zmat.transpose() - zmat

                # Lees Edwards boundary:
                dxij[dzij >  lz/2.] -= srate[frame]*lx
                dxij[dzij < -lz/2.] += srate[frame]*lx

                # peridodic:
                dxij[dxij >  lx/2.] -= lx
                dzij[dzij >  lz/2.] -= lz

                dxij[dxij < -lx/2.] += lx
                dzij[dzij < -lz/2.] += lz

                dij = np.sqrt(dxij**2 + dzij**2) # Absolute distance btw each pair
                tij = np.arctan2(dzij, dxij)     # Angle btw each pair
                wij = np.outer(w, w)     # outter product of angular velocity pairs
                np.fill_diagonal(wij, 0) # force setting self-correlation to zero

                for ij in range(len(rbin[0:-1])):
                    condr = np.logical_and(dij >= rbin[ij], dij < (rbin[ij] + dr))
                    t1ij  = tij[condr]
                    w1ij  = wij[condr] 
                    theta_surf = (dtheta/2) * (2*rbin[ij]*dr + dr**2) #different from michel's code

                    for ik in range(len(thetabin[0:-1])):
                        condt = np.logical_and(t1ij >= thetabin[ik], t1ij < (thetabin[ik] + dtheta))
                        wcorr[ij, ik] += np.sum(w1ij[condt])/theta_surf

            #wcorrtheta /= npp/lx/lz  # normalize wrt bulk density value
            wcorr /= len(SSi)         # norm wrt number of steps
            wcorr /= np.abs(np.mean(wcorr))   # norm wrt mean

            # Writing the calculated PDF array into a text file
            txtFile = open(f'{workDir}/{wCorrFile}', 'w')
            txtFile.write('# r bins \n')
            txtFile.write(" ".join(map(str, rbin)))
            txtFile.write("\n\n")

            txtFile.write('# theta bins \n')
            txtFile.write(" ".join(map(str, thetabin)))
            txtFile.write("\n\n")

            txtFile.write("\n".join(" ".join(map(str, row)) for row in wcorr) + "\n")
            txtFile.close()

            #print(f'Done - NP_{str(npp)}/phi_{phir}\n')
            del wcorr, dtheta, dr, rmin, rmax, rbin, thetabin, dij, tij, wij, mat, xp, zp, w

        else:
            print(f'Either DNE or correlation file already exists in: {workDir}')
            
##############################################################################################

def rigidpairs():
    print(f'\n[rigidpairs]\n')
    wCorrFile = 'angVel_Corr_rigidpairs.txt'
    
    #wCorrFile = 'angVel_Corr_allparticles_nomean.txt'
    for _, phii in enumerate(phis[dirIdx]):
        suffs   = [f'phi_{phii}', f'phi_{phii}/ar_1.4/Vr_0.5/run_1', f'phi_{phii}/ar_1.4/Vr_0.5/run_2']
        workDir = f'{topDirs[dirIdx]}/{suffs[dirIdx]}'
        
        if (not os.path.exists(f'{workDir}/{wCorrFile}')) or override:
            print(f'Operating on - phi: {phii}')
            rigFile       = open(glob.glob(f'{workDir}/rig_*.dat')[0])
            matches       = glob.glob(f'{workDir}/D2N*.dat') or glob.glob(f'{workDir}/random_seed.dat')
            seedPath      = Path(matches[0]) if matches else None
            ranSeed       = np.genfromtxt(open(seedPath))
            rigClusterIDs = readFiles.rigListFlat(rigFile)

            #ranSeedFile = glob.glob(f'{workDir}/D2N*.dat')[0] #"random_seed.dat"
            datFile     = glob.glob(f'{workDir}/data_*')[0]
            parFile     = glob.glob(f'{workDir}/par_*')[0]
            datdata     = np.genfromtxt(datFile)
            srate       = datdata[:, 2]
            minGap      = datdata[:,13]

            # Readind particle sizes and reading parameters files into a list
            particleSize = np.genfromtxt(open(seedPath), skip_header=2, usecols=-1)
            parList      = readFiles.readParFile(open(parFile))

            # Box parameters
            #npp = int(np.genfromtxt(datFile, skip_header = 1, max_rows=1, comments='_')[2])
            npp = np.shape(ranSeed)[0]
            lx  = np.genfromtxt(datFile, skip_header=3, max_rows=1, comments = '_')[2]
            lz  = np.genfromtxt(datFile, skip_header=5, max_rows=1, comments = '_')[2]

            # Bin parameters
            dtheta   = 12   # in degrees
            dr       = 0.5  # in unit length
            dtheta  *= np.pi/180  # converting to radians
            rmin     = np.min(particleSize) + np.min(minGap)
            rmax     = np.max([lx, lz])/2.
            rbin     = np.arange(rmin,   rmax + dr,      dr)
            thetabin = np.arange(-np.pi, np.pi + dtheta, dtheta)
            wcorr    = np.zeros((len(rbin), len(thetabin))) # initializing the PDF array

            SSi  = range(off, len(parList))

            for frame in tqdm(SSi, desc=f"{dirOl[dirIdx]}% overlap; phi: {phii}", leave=True, total=len(SSi)):
            #for ii, mat in enumerate(SSi):
                mat = parList[frame].copy()
                xp  = mat[:, 2].copy()
                zp  = mat[:, 3].copy() # all particle co-ordinates
                w   = mat[:, 8].copy()
                w  /= srate[frame] #angular velcoity
                w  -= np.mean(w)   #fluctuation

                # Inter-particle distances array 
                xmat, zmat = np.outer(xp, np.ones(len(xp))), np.outer(zp, np.ones(len(xp)))
                dxij, dzij = xmat.transpose() - xmat, zmat.transpose() - zmat

                # rigid mat
                rigBool = np.zeros(npp, dtype = bool)
                rigBool[list(set(rigClusterIDs[frame]))] = True
                rigMat = np.logical_and.outer(rigBool, rigBool) # True if both ij are rigid

                # Lees Edwards boundary:
                dxij[dzij >  lz/2.] -= srate[frame]*lx
                dxij[dzij < -lz/2.] += srate[frame]*lx
                
                # peridodic:
                dxij[dxij >  lx/2.] -= lx
                dzij[dzij >  lz/2.] -= lz
                
                dxij[dxij < -lx/2.] += lx
                dzij[dzij < -lz/2.] += lz

                dij = np.sqrt(dxij**2 + dzij**2) # Absolute distance btw each pair
                tij = np.arctan2(dzij, dxij)     # Angle btw each pair
                wij = np.outer(w, w) # outter product of angular velocity pairs
                np.fill_diagonal(wij, 0) # force setting self-correlation to zero
                
                for ij in range(len(rbin[0:-1])):
                    condr = np.logical_and(dij >= rbin[ij], dij < (rbin[ij] + dr))
                    t1ij  = tij[condr & rigMat]
                    w1ij  = wij[condr & rigMat]
                    theta_surf = (dtheta/2) * (2*rbin[ij]*dr + dr**2) #different from michel's code

                    for ik in range(len(thetabin[0:-1])):
                        condt = np.logical_and(t1ij >= thetabin[ik], t1ij < (thetabin[ik] + dtheta))
                        wcorr[ij, ik] += np.sum(w1ij[condt])/theta_surf

            #wcorrtheta /= npp/lx/lz  # normalize wrt bulk density value
            wcorr /= len(SSi)         # norm wrt number of steps
            wcorr /= np.abs(np.mean(wcorr))   # norm wrt mean

            # Writing the calculated PDF array into a text file
            txtFile = open(f'{workDir}/{wCorrFile}', 'w')
            txtFile.write('# r bins \n')
            txtFile.write(" ".join(map(str, rbin)))
            txtFile.write("\n\n")

            txtFile.write('# theta bins \n')
            txtFile.write(" ".join(map(str, thetabin)))
            txtFile.write("\n\n")

            txtFile.write("\n".join(" ".join(map(str, row)) for row in wcorr) + "\n")
            txtFile.close()

            #print(f'Done - NP_{str(npp)}/phi_{phir}\n')
            del wcorr, dtheta, dr, rmin, rmax, rbin, thetabin, dij, tij, wij, mat, xp, zp, w

        else:
            print(f'Either DNE or correlation file already exists in: {workDir}')

##############################################################################################

def nonrigidpairs():
    print(f'\n[nonrigidpairs]\n')
    wCorrFile = 'angVel_Corr_nonrigid.txt'
    #wCorrFile = 'angVel_Corr_nonrigid_nomean.txt'
    
    for _, phii in enumerate(phis[dirIdx]):
        suffs   = [f'phi_{phii}', f'phi_{phii}/ar_1.4/Vr_0.5/run_1', f'phi_{phii}/ar_1.4/Vr_0.5/run_2']
        workDir = f'{topDirs[dirIdx]}/{suffs[dirIdx]}'
        print(f' {workDir}')
        if (not os.path.exists(f'{workDir}/{wCorrFile}')) or override:
            #print(f'Operating on - phi: {phik}')
            rigFile       = open(glob.glob(f'{workDir}/rig_*.dat')[0])
            matches       = glob.glob(f'{workDir}/D2N*.dat') or glob.glob(f'{workDir}/random_seed.dat')
            seedPath      = Path(matches[0]) if matches else None
            ranSeed       = np.genfromtxt(open(seedPath))
            rigClusterIDs = readFiles.rigListFlat(rigFile)

            #ranSeedFile = glob.glob(f'{workDir}/D2N*.dat')[0] #"random_seed.dat"
            datFile     = glob.glob(f'{workDir}/data_*')[0]
            parFile     = glob.glob(f'{workDir}/par_*')[0]
            datdata     = np.genfromtxt(datFile)
            srate       = datdata[:, 2]
            minGap      = datdata[:,13]

            # Readind particle sizes and reading parameters files into a list
            particleSize = np.genfromtxt(open(seedPath), skip_header=2, usecols=-1)
            parList      = readFiles.readParFile(open(parFile))

            # Box parameters
            #npp = int(np.genfromtxt(datFile, skip_header = 1, max_rows=1, comments='_')[2])
            npp = np.shape(ranSeed)[0]
            lx  = np.genfromtxt(datFile, skip_header=3, max_rows=1, comments = '_')[2]
            lz = np.genfromtxt(datFile, skip_header=5, max_rows=1, comments = '_')[2]

            # Bin parameters
            dtheta   = 12   # in degrees
            dr       = 0.5  # in unit length
            dtheta  *= np.pi/180  # converting to radians
            rmin     = np.min(particleSize) + np.min(minGap)
            rmax     = np.max([lx, lz])/2.
            rbin     = np.arange(rmin,   rmax + dr,      dr)
            thetabin = np.arange(-np.pi, np.pi + dtheta, dtheta)
            wcorr    = np.zeros((len(rbin), len(thetabin))) # initializing the PDF array
            SSi      = range(off, len(parList))

            for frame in tqdm(SSi, desc=f"{dirOl[dirIdx]}% overlap; phi: {phii}", leave=True, total=len(SSi)):
            #for ii, mat in enumerate(SSi):
                mat = parList[frame].copy()
                xp  = mat[:,2].copy()
                zp  = mat[:,3].copy() # all particle co-ordinates
                w   = mat[:,8].copy()
                w  /= srate[frame] #angular velcoity
                w  -= np.mean(w) #fluctuation

                # Inter-particle distances array 
                xmat, zmat = np.outer(xp, np.ones(len(xp))), np.outer(zp, np.ones(len(xp)))
                dxij, dzij = xmat.transpose() - xmat, zmat.transpose() - zmat

                # rigid mat
                rigBool = np.zeros(npp, dtype=bool)
                rigBool[list(set(rigClusterIDs[frame]))] = True
                rigMat = np.logical_or.outer(rigBool, rigBool) # False if both ij are non-rigid

                # Lees Edwards boundary:
                dxij[dzij >  lz/2.] -= srate[frame]*lx
                dxij[dzij < -lz/2.] += srate[frame]*lx

                # peridodic:
                dxij[dxij >  lx/2.] -= lx
                dzij[dzij >  lz/2.] -= lz
                
                dxij[dxij < -lx/2.] += lx
                dzij[dzij < -lz/2.] += lz

                dij = np.sqrt(dxij**2 + dzij**2) # Absolute distance btw each pair
                tij = np.arctan2(dzij, dxij)     # Angle btw each pair
                wij = np.outer(w, w) # outter product of angular velocity pairs
                np.fill_diagonal(wij, 0) # force setting self-correlation to zero
                
                for ij in range(len(rbin[0:-1])):
                    condr = np.logical_and(dij >= rbin[ij], dij < (rbin[ij] + dr))
                    t1ij  = tij[condr & ~rigMat]
                    w1ij  = wij[condr & ~rigMat]
                    theta_surf = (dtheta/2) * (2*rbin[ij]*dr + dr**2) #area of sector

                    for ik in range(len(thetabin[0:-1])):
                        condt = np.logical_and(t1ij >= thetabin[ik], t1ij < (thetabin[ik] + dtheta))
                        wcorr[ij, ik] += np.sum(w1ij[condt])/theta_surf

            #wcorrtheta /= npp/lx/lz  # normalize wrt bulk density value
            wcorr /= len(SSi)         # norm wrt number of steps
            wcorr /= np.abs(np.mean(wcorr))   # norm wrt mean

            # Writing the calculated PDF array into a text file
            txtFile = open(f'{workDir}/{wCorrFile}', 'w')
            txtFile.write('# r bins \n')
            txtFile.write(" ".join(map(str, rbin)))
            txtFile.write("\n\n")

            txtFile.write('# theta bins \n')
            txtFile.write(" ".join(map(str, thetabin)))
            txtFile.write("\n\n")

            txtFile.write("\n".join(" ".join(map(str, row)) for row in wcorr) + "\n")
            txtFile.close()

            #print(f'Done - NP_{str(npp)}/phi_{phir}\n')
            del wcorr, dtheta, dr, rmin, rmax, rbin, thetabin, dij, tij, wij, mat, xp, zp, w

        else:
            print(f'Either DNE or correlation file already exists in: {workDir}')

##############################################################################################

def rignonrigpairs():
    print(f'\n[rignonrigpairs]\n')
    wCorrFile = 'angVel_Corr_rignonrig.txt'
    #wCorrFile = 'angVel_Corr_rignonrig_nomean.txt'
    for sigma in stress:
        for _, phik in enumerate(phi):
            phir    = '{:.3f}'.format(phik)
            workDir = f'{topDir}/sigma_{sigma}/phi_{phir}/'
            if os.path.exists(workDir):
                if (not os.path.exists(f'{workDir}/{wCorrFile}')) or override:
                    #print(f'operating on - phi: {phik}')
                    rigFile       = open(glob.glob(f'{workDir}/rig_*.dat')[0])
                    rigClusterIDs = readFiles.rigListFlat(rigFile)

                    ranSeedFile = glob.glob(f'{workDir}/D2N*.dat')[0] #"random_seed.dat"
                    datFile     = glob.glob(f'{workDir}/data_*')[0]
                    parFile     = glob.glob(f'{workDir}/par_*')[0]
                    datdata     = np.genfromtxt(datFile)
                    srate       = datdata[:, 2]
                    minGap      = datdata[:,13]

                    # Readind particle sizes and reading parameters files into a list
                    particleSize = np.genfromtxt(ranSeedFile, skip_header=2, usecols=-1)
                    parList      = readFiles.readParFile(open(parFile))

                    # Box parameters
                    npp = int(np.genfromtxt(datFile, skip_header = 1, max_rows=1, comments='_')[2])
                    lx  = np.genfromtxt(datFile, skip_header=3, max_rows=1, comments = '_')[2]
                    lz = np.genfromtxt(datFile, skip_header=5, max_rows=1, comments = '_')[2]

                    # Bin parameters
                    dtheta    = 12   # in degrees
                    dr        = 0.5  # in unit length
                    dtheta   *= np.pi/180  # converting to radians
                    rmin      = np.min(particleSize) + np.min(minGap)
                    rmax      = np.max([lx, lz])/2.
                    rbin      = np.arange(rmin,   rmax + dr,      dr)
                    thetabin  = np.arange(-np.pi, np.pi + dtheta, dtheta)
                    wcorr     = np.zeros((len(rbin), len(thetabin))) # initializing the PDF array

                    SSi  = range(off, len(parList))

                    for frame in tqdm(SSi, desc=f"stress: {sigma}, phi: {phir}", leave=True, total=len(SSi)):
                    #for ii, mat in enumerate(SSi):
                        mat = parList[frame].copy()
                        xp  = mat[:,2].copy()
                        zp  = mat[:,3].copy() # all particle co-ordinates
                        w   = mat[:,8].copy()
                        w  /= srate[frame] #angular velcoity
                        w  -= np.mean(w) #fluctuation

                        # Inter-particle distances array 
                        xmat, zmat = np.outer(xp, np.ones(len(xp))), np.outer(zp, np.ones(len(xp)))
                        dxij, dzij = xmat.transpose() - xmat, zmat.transpose() - zmat

                        # rigid- non rigid mat
                        rigBool = np.zeros(npp, dtype=bool)
                        rigBool[list(set(rigClusterIDs[frame]))] = True
                        rignonrigMat = np.logical_xor.outer(rigBool, rigBool).astype(bool) # only rig-nonrig pairs are True

                        # Lees Edwards boundary:
                        dxij[dzij >  lz/2.] -= srate[frame]*lx
                        dxij[dzij < -lz/2.] += srate[frame]*lx

                        # peridodic:
                        dxij[dxij >  lx/2.] -= lx
                        dzij[dzij >  lz/2.] -= lz
                        
                        dxij[dxij < -lx/2.] += lx
                        dzij[dzij < -lz/2.] += lz

                        dij = np.sqrt(dxij**2 + dzij**2) # Absolute distance btw each pair
                        tij = np.arctan2(dzij, dxij)     # Angle btw each pair
                        wij = np.outer(w, w) # outter product of angular velocity pairs
                        np.fill_diagonal(wij, 0) # force setting self-correlation to zero
                        
                        for ij in range(len(rbin[0:-1])):
                            condr = np.logical_and(dij >= rbin[ij], dij < (rbin[ij] + dr))
                            t1ij  = tij[condr & rignonrigMat]
                            w1ij  = wij[condr & rignonrigMat]
                            theta_surf = (dtheta/2) * (2*rbin[ij]*dr + dr**2) #area of sector

                            for ik in range(len(thetabin[0:-1])):
                                condt = np.logical_and(t1ij >= thetabin[ik], t1ij < (thetabin[ik] + dtheta))
                                wcorr[ij, ik] += np.sum(w1ij[condt])/theta_surf

                    #wcorrtheta /= npp/lx/lz  # normalize wrt bulk density value
                    wcorr /= len(SSi)         # norm wrt number of steps
                    wcorr /= np.abs(np.mean(wcorr))   # norm wrt mean

                    # Writing the calculated PDF array into a text file
                    txtFile = open(f'{workDir}/{wCorrFile}', 'w')
                    txtFile.write('# r bins \n')
                    txtFile.write(" ".join(map(str, rbin)))
                    txtFile.write("\n\n")

                    txtFile.write('# theta bins \n')
                    txtFile.write(" ".join(map(str, thetabin)))
                    txtFile.write("\n\n")

                    txtFile.write("\n".join(" ".join(map(str, row)) for row in wcorr) + "\n")
                    txtFile.close()

                    #print(f'Done - NP_{str(npp)}/phi_{phir}\n')
                    del wcorr, dtheta, dr, rmin, rmax, rbin, thetabin, dij, tij, wij, mat, xp, zp, w

            else:
                print(f'{workDir} - Not found')

##############################################################################################

def kclusters(contmatrix, k=3):
    cordination = contmatrix.sum(axis=1)
    #neighbors   = {i: np.where(contMat[i] == 1)[0] for i in range(contMat.shape[0])}
    knodes      = set(np.where(cordination >= k)[0])
    neighbors   = {i: [j for j in np.where(contmatrix[i] == 1)[0] 
                   if j in knodes] for i in knodes}
    
    visited  = set()
    clusters = []

    for node in knodes:
        if node not in visited:
            stack = [node]
            cluster = set()

            while stack:
                current = stack.pop()
                if current not in visited:
                    visited.add(current)
                    cluster.add(current)
                    stack.extend(neighbors[current])

            clusters.append(cluster)
            
    return clusters

##################################################################################

def kneigh(k=3):
    print(f'\n[k-neighbors]\n')
    wCorrFile = f'angVel_Corr_k{k}.txt'
    #wCorrFile = 'angVel_Corr_k{k}_nomean.txt'
    for sigma in stress:
        for _, phik in enumerate(phi):
            phir    = '{:.3f}'.format(phik)
            workDir = f'{topDir}/sigma_{sigma}/phi_{phir}/'
            if os.path.exists(workDir):
                if (not os.path.exists(f'{workDir}/{wCorrFile}')) or override:
                    ranSeed = glob.glob(f'{workDir}/D2N*.dat')[0]   #"random_seed.dat"
                    datFile = glob.glob(f'{workDir}/data_*.dat')[0]
                    parFile = glob.glob(f'{workDir}/par_*.dat')[0]
                    intPath = glob.glob(f'{workDir}/int_*.dat')[0]
                    datdata = np.genfromtxt(datFile)
                    srate   = datdata[:, 2]
                    minGap  = datdata[:,13]

                    # Readind particle sizes and reading parameters files into a list
                    particleSize = np.genfromtxt(ranSeed, skip_header=2, usecols=-1)
                    parList      = readFiles.readParFile(open(parFile))
                    intList      = readFiles.interactionsList(open(intPath))

                    # Box parameters
                    npp = int(np.genfromtxt(datFile, skip_header = 1, max_rows=1, comments='_')[2])
                    lx  = np.genfromtxt(datFile, skip_header=3, max_rows=1, comments = '_')[2]
                    lz  = np.genfromtxt(datFile, skip_header=5, max_rows=1, comments = '_')[2]

                    # Bin parameters
                    dtheta   = 12   # in degrees
                    dr       = 0.5  # in unit length
                    dtheta  *= np.pi/180  # converting to radians
                    rmin     = np.min(particleSize) + np.min(minGap)
                    rmax     = np.max([lx, lz])/2.
                    rbin     = np.arange(rmin,   rmax + dr,      dr)
                    thetabin = np.arange(-np.pi, np.pi + dtheta, dtheta)
                    wcorr    = np.zeros((len(rbin), len(thetabin))) # initializing the PDF array

                    SSi  = range(off, len(parList))

                    for frame in tqdm(SSi, desc=f"stress: {sigma}, phi: {phir}", leave=True, total=len(SSi)):
                        # Getting contMat from interactions
                        frameList = intList[frame].copy()
                        p1        = frameList[:, 0].astype(int).copy()
                        p2        = frameList[:, 1].astype(int).copy()
                        contState = frameList[:,10].copy()
                        contMat   = np.zeros((npp, npp), dtype=np.uint8)
                        mask      = contState == 2
                        contMat[p1[mask], p2[mask]] = 1
                        contMat[p2[mask], p1[mask]] = 1
                        
                        # k clusters
                        kneighclusters = kclusters(contMat, k=k)
                        kclusterFlat   = [item for subset in kneighclusters for item in subset]
                        
                        # Particle params
                        mat = parList[frame].copy()
                        xp  = mat[:, 2].copy()
                        zp  = mat[:, 3].copy() # all particle co-ordinates
                        w   = mat[:, 8].copy()
                        w  /= srate[frame] #angular velcoity
                        w  -= np.mean(w)   #fluctuation

                        # Inter-particle distances array 
                        xmat, zmat = np.outer(xp, np.ones(len(xp))), np.outer(zp, np.ones(len(xp)))
                        dxij, dzij = xmat.transpose() - xmat, zmat.transpose() - zmat

                        # rigid mat
                        kneighBool = np.zeros(npp, dtype = bool)
                        kneighBool[list(set(kclusterFlat))] = True
                        kneighMat = np.outer(kneighBool, kneighBool)

                        # Lees Edwards boundary:
                        dxij[dzij >  lz/2.] -= srate[frame]*lx
                        dxij[dzij < -lz/2.] += srate[frame]*lx
                        
                        # peridodic:
                        dxij[dxij >  lx/2.] -= lx
                        dzij[dzij >  lz/2.] -= lz
                        
                        dxij[dxij < -lx/2.] += lx
                        dzij[dzij < -lz/2.] += lz

                        dij = np.sqrt(dxij**2 + dzij**2) # Absolute distance btw each pair
                        tij = np.arctan2(dzij, dxij)     # Angle btw each pair
                        wij = np.outer(w, w)     # outter product of angular velocity pairs
                        np.fill_diagonal(wij, 0) # force setting self-correlation to zero
                        
                        for ij in range(len(rbin[0:-1])):
                            condr = np.logical_and(dij >= rbin[ij], dij < (rbin[ij] + dr))
                            t1ij  = tij[condr & kneighMat]
                            w1ij  = wij[condr & kneighMat]
                            theta_surf = (dtheta/2) * (2*rbin[ij]*dr + dr**2) #different from michel's code

                            for ik in range(len(thetabin[0:-1])):
                                condt = np.logical_and(t1ij >= thetabin[ik], t1ij < (thetabin[ik] + dtheta))
                                wcorr[ij, ik] += np.sum(w1ij[condt])/theta_surf

                    #wcorrtheta /= npp/lx/lz  # normalize wrt bulk density value
                    wcorr /= len(SSi)         # norm wrt number of steps
                    wcorr /= np.abs(np.mean(wcorr))   # norm wrt mean

                    # Writing the calculated PDF array into a text file
                    txtFile = open(f'{workDir}/{wCorrFile}', 'w')
                    txtFile.write('# r bins \n')
                    txtFile.write(" ".join(map(str, rbin)))
                    txtFile.write("\n\n")

                    txtFile.write('# theta bins \n')
                    txtFile.write(" ".join(map(str, thetabin)))
                    txtFile.write("\n\n")

                    txtFile.write("\n".join(" ".join(map(str, row)) for row in wcorr) + "\n")
                    txtFile.close()

                    #print(f'Done - NP_{str(npp)}/phi_{phir}\n')
                    del wcorr, dtheta, dr, rmin, rmax, rbin, thetabin, dij, tij, wij, mat, xp, zp, w

            else:
                print(f'{workDir} - Not found')

##################################################################################
   
def nonkneigh(k=3):
    print(f'\n[non k-neighbors]\n')
    wCorrFile = f'angVel_Corr_nonk{k}.txt'
    #wCorrFile = 'angVel_Corr_nonk{k}_nomean.txt'
    for sigma in stress:
        for _, phik in enumerate(phi):
            phir    = '{:.3f}'.format(phik)
            workDir = f'{topDir}/sigma_{sigma}/phi_{phir}/'
            if os.path.exists(workDir):
                if (not os.path.exists(f'{workDir}/{wCorrFile}')) or override:
                    ranSeed = glob.glob(f'{workDir}/D2N*.dat')[0]   #"random_seed.dat"
                    datFile = glob.glob(f'{workDir}/data_*.dat')[0]
                    parFile = glob.glob(f'{workDir}/par_*.dat')[0]
                    intPath = glob.glob(f'{workDir}/int_*.dat')[0]
                    datdata = np.genfromtxt(datFile)
                    srate   = datdata[:, 2]
                    minGap  = datdata[:,13]

                    # Readind particle sizes and reading parameters files into a list
                    particleSize = np.genfromtxt(ranSeed, skip_header=2, usecols=-1)
                    parList      = readFiles.readParFile(open(parFile))
                    intList      = readFiles.interactionsList(open(intPath))

                    # Box parameters
                    npp = int(np.genfromtxt(datFile, skip_header = 1, max_rows=1, comments='_')[2])
                    lx  = np.genfromtxt(datFile, skip_header=3, max_rows=1, comments = '_')[2]
                    lz  = np.genfromtxt(datFile, skip_header=5, max_rows=1, comments = '_')[2]

                    # Bin parameters
                    dtheta    = 12   # in degrees
                    dr        = 0.5  # in unit length
                    dtheta   *= np.pi/180  # converting to radians
                    rmin      = np.min(particleSize) + np.min(minGap)
                    rmax      = np.max([lx, lz])/2.
                    rbin      = np.arange(rmin,   rmax + dr,      dr)
                    thetabin  = np.arange(-np.pi, np.pi + dtheta, dtheta)
                    wcorr     = np.zeros((len(rbin), len(thetabin))) # initializing the PDF array

                    SSi  = range(off, len(parList))

                    for frame in tqdm(SSi, desc=f"stress: {sigma}, phi: {phir}", leave=True, total=len(SSi)):
                        # Getting contMat from interactions
                        frameList = intList[frame].copy()
                        p1        = frameList[:, 0].astype(int).copy()
                        p2        = frameList[:, 1].astype(int).copy()
                        contState = frameList[:,10].copy()
                        contMat   = np.zeros((npp, npp), dtype=np.uint8)
                        mask      = contState == 2
                        contMat[p1[mask], p2[mask]] = 1
                        contMat[p2[mask], p1[mask]] = 1
                        
                        # k clusters
                        kneighclusters = kclusters(contMat, k=k)
                        kclusterFlat   = [item for subset in kneighclusters for item in subset]
                        
                        # Particle params
                        mat = parList[frame].copy()
                        xp  = mat[:, 2].copy()
                        zp  = mat[:, 3].copy() # all particle co-ordinates
                        w   = mat[:, 8].copy()
                        w  /= srate[frame] #angular velcoity
                        w  -= np.mean(w)   #fluctuation

                        # Inter-particle distances array 
                        xmat, zmat = np.outer(xp, np.ones(len(xp))), np.outer(zp, np.ones(len(xp)))
                        dxij, dzij = xmat.transpose() - xmat, zmat.transpose() - zmat

                        # rigid mat
                        kneighBool = np.zeros(npp, dtype = bool)
                        kneighBool[list(set(kclusterFlat))] = True
                        kneighMat = np.outer(kneighBool, kneighBool)

                        # Lees Edwards boundary:
                        dxij[dzij >  lz/2.] -= srate[frame]*lx
                        dxij[dzij < -lz/2.] += srate[frame]*lx
                        
                        # peridodic:
                        dxij[dxij >  lx/2.] -= lx
                        dzij[dzij >  lz/2.] -= lz
                        
                        dxij[dxij < -lx/2.] += lx
                        dzij[dzij < -lz/2.] += lz

                        dij = np.sqrt(dxij**2 + dzij**2) # Absolute distance btw each pair
                        tij = np.arctan2(dzij, dxij)     # Angle btw each pair
                        wij = np.outer(w, w)     # outter product of angular velocity pairs
                        np.fill_diagonal(wij, 0) # force setting self-correlation to zero
                        
                        for ij in range(len(rbin[0:-1])):
                            condr = np.logical_and(dij >= rbin[ij], dij < (rbin[ij] + dr))
                            t1ij  = tij[condr & ~kneighMat]
                            w1ij  = wij[condr & ~kneighMat]
                            theta_surf = (dtheta/2) * (2*rbin[ij]*dr + dr**2) #different from michel's code

                            for ik in range(len(thetabin[0:-1])):
                                condt = np.logical_and(t1ij >= thetabin[ik], t1ij < (thetabin[ik] + dtheta))
                                wcorr[ij, ik] += np.sum(w1ij[condt])/theta_surf

                    #wcorrtheta /= npp/lx/lz  # normalize wrt bulk density value
                    wcorr /= len(SSi)         # norm wrt number of steps
                    wcorr /= np.abs(np.mean(wcorr))   # norm wrt mean

                    # Writing the calculated PDF array into a text file
                    txtFile = open(f'{workDir}/{wCorrFile}', 'w')
                    txtFile.write('# r bins \n')
                    txtFile.write(" ".join(map(str, rbin)))
                    txtFile.write("\n\n")

                    txtFile.write('# theta bins \n')
                    txtFile.write(" ".join(map(str, thetabin)))
                    txtFile.write("\n\n")

                    txtFile.write("\n".join(" ".join(map(str, row)) for row in wcorr) + "\n")
                    txtFile.close()

                    #print(f'Done - NP_{str(npp)}/phi_{phir}\n')
                    del wcorr, dtheta, dr, rmin, rmax, rbin, thetabin, dij, tij, wij, mat, xp, zp, w

            else:
                print(f'{workDir} - Not found')
                
# terminal dispatcher
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Angular velocity correlations')
    parser.add_argument('mode', choices=['allparticles', 'rigidpairs', 'nonrigidpairs', 'rignonrigpairs', 'kneighbor', 'nonkneighbor', 'all'],
                        help='Which correlation to compute')
    args = parser.parse_args()

    if   args.mode == 'allparticles':   allparticles()
    elif args.mode == 'rigidpairs':     rigidpairs()
    elif args.mode == 'nonrigidpairs':  nonrigidpairs()
    elif args.mode == 'rignonrigpairs': rignonrigpairs()
    elif args.mode == 'kneighbor':      kneigh(k=3)
    elif args.mode == 'nonkneighbor':   nonkneigh(k=3)
    elif args.mode == 'all':
        allparticles(); rigidpairs(); nonrigidpairs(); rignonrigpairs(); kneigh(k=3); nonkneigh(k=3)