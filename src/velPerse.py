import numpy as np # type: ignore
import os
import glob
import src.readFiles as readFiles # type: ignore
"""
February 20, 2026
RVP

This script is used to calculate angular velocity persistence in dense suspensions using auto correlation function
"""

# def rigList(rigFile):
#     hashCounter = -4
#     clusterIDs  = []
#     temp = []
#     for line in rigFile:
#         if line[0] == '#':
#             hashCounter += 1
#             if len(temp) > 0:
#                 clusterIDs.append(temp)
#                 temp = []
#         elif hashCounter >= 0:
#             temp.append(line.strip())
            
#     rigClusterIDsList = []
#     for _, sampleList in enumerate(clusterIDs):
#         tempList = []
#         for kk in range(len(sampleList)):
#             tempList.append([int(indx) for indx in sampleList[kk].split(',')])
#         rigClusterIDsList.append(tempList)
#     return rigClusterIDsList

npp     = 1000
phi     = [0.77]#[0.72, 0.74, 0.75, 0.76, 0.765, 0.77, 0.78, 0.785, 0.79, 0.795, 0.80]
ar      = [2.0]    #, 1.4, 2.0, 4.0]
vr      = ['0.5'] #['0.25', '0.5', '0.75']
numRuns = 1
off     = 100

topDir      = "/Volumes/rahul_2TB/high_bidispersity/new_data"
rigPersFile = "velPers.txt"

for j, arj in enumerate(ar):
    for k, phik in enumerate(phi):
        phir = '{:.3f}'.format(phik) if len(str(phik).split('.')[1]) > 2 else '{:.2f}'.format(phik)
        for l, vrl in enumerate(vr):
            for m in range(numRuns):
                workDir = f'{topDir}/NP_{npp}/phi_{phir}/ar_{arj}/vr_{vrl}/run_{m+1}'
                if os.path.exists(workDir):
                    if not os.path.exists(f'{workDir}/{rigPersFile}'):
                        print(f'Operating on - phi: {phik}, ar: {arj}, vr: {vrl}')
                        rigFile       = open(glob.glob(f'{workDir}/rig_*.dat')[0])
                        rigClusterIDs = readFiles.rigListFlat(rigFile)
                        
                        ranSeedFile = glob.glob(f'{workDir}/random_*.dat')[0] #"random_seed.dat"
                        datFile     = glob.glob(f'{workDir}/data_*')[0]
                        parFile     = glob.glob(f'{workDir}/par_*')[0]

                        # Readind particle sizes and reading parameters files into a list
                        particleSize = np.genfromtxt(ranSeedFile, skip_header=2, usecols=-1)
                        parList      = readFiles.readParFile(open(parFile))

                        # Box dimensions
                        lx = np.genfromtxt(datFile, skip_header=3, max_rows=1, comments = '_')[2]
                        lz = np.genfromtxt(datFile, skip_header=5, max_rows=1, comments = '_')[2]

                        #parLines = parPath.readlines()
                        parList  = readFiles.readParFile(parFile)
                        datArr   = np.genfromtxt(datFile)
                        minGap = np.genfromtxt(datFile)
                        # PDF parameters
                        dtheta = 5    # in degrees
                        dr     = 0.2  # in unit length
                        #off    = 100  # no. of timesteps to skip for steady state

                        # Bin parameters
                        dtheta   *= np.pi/180  # converting to radians
                        rmin      = (np.max(particleSize) + np.min(minGap)) if sizePair == 'll' else (np.min(particleSize) + np.min(minGap))
                        rmax      = np.max([lx, lz])/2.
                        rbin      = np.arange(rmin,   rmax + dr,      dr)
                        thetabin  = np.arange(-np.pi, np.pi + dtheta, dtheta)
                        g_r_theta = np.zeros((len(rbin), len(thetabin))) # initializing the PDF array

                        SSi = parList[off:] # parameter arrays for all time steps to consider

                        for _, (ii, mat) in tqdm(enumerate(enumerate(SSi)), desc="Progress", leave=False, total=len(SSi)):
                        #for ii, mat in enumerate(SSi):
                            xp, zp = mat[:,2], mat[:,3] # all particle co-ordinates

                            if sizePair in ['ss', 'll']:
                                cond = (mat[:, 1] == 1) if sizePair == 'ss' else (mat[:, 1] > 1)
                                xp, zp = xp[cond], zp[cond]

                            # Inter-particle distances array 
                            xmat, zmat = np.outer(xp, np.ones(len(xp))), np.outer(zp, np.ones(len(xp)))
                            dxij, dzij = xmat.transpose() - xmat,        zmat.transpose() - zmat
                            
                            # Lees Edwards boundary:
                            dxij[dzij > lz/2.]  -= gamma[ii]*lx
                            dzij[dzij > lz/2.]  -= lz
                            
                            dxij[dzij < -lz/2.] += gamma[ii]*lx
                            dzij[dzij < -lz/2.] += lz
                            
                            # X peridodic:
                            dxij[dxij >  lx/2.] -= lx
                            dxij[dxij < -lx/2.] += lx
                        
                            dij = np.sqrt(dxij**2 + dzij**2) # Absolute distance btw each pair
                            tij = np.arctan2(dzij, dxij)     # Angle btw each pair
                            
                            dij1 = np.zeros([dij.shape[0],dij.shape[1]])
                        
                            if sizePair == 'sl':
                                for im in range(dij.shape[0]):
                                    for ikk in range(dij.shape[1]):
                                        cond2 = (mat[im,1] != mat[ikk,1])
                                        dij1[im, ikk] = cond2
                                dij *= dij1

                            del xp, zp, xmat, zmat, dxij, dzij, dij1
                            
                            for ij in range(len(rbin[0:-1])):
                                condr = np.logical_and(dij >= rbin[ij], dij < (rbin[ij] + dr))
                                t1ij  = tij[condr]
                                theta_surf = (dtheta/2) * (2*rbin[ij]*dr + dr**2) #different from michel's code
                                for ik in range(len(thetabin[0:-1])):
                                    condt = np.logical_and(t1ij >= thetabin[ik], t1ij < (thetabin[ik] + dtheta))
                                    g_r_theta[ij, ik] += np.sum(condt)/theta_surf
                        
                        g_r_theta /= npp/lx/lz           # normalize wrt bulk density value
                        g_r_theta /= len(SSi)            # norm wrt number of steps
                        g_r_theta /= np.mean(g_r_theta)  # norm wrt mean
                    
                        # Writing the calculated PDF array into a text file
                        txtFile = open(f'{dataname}/PDF_{sizePair}_g_r_theta.txt', 'w')
                        txtFile.write('# r bins \n')
                        txtFile.write(" ".join(map(str, rbin)))
                        txtFile.write("\n\n")

                        txtFile.write('# theta bins \n')
                        txtFile.write(" ".join(map(str, thetabin)))
                        txtFile.write("\n\n")

                        txtFile.write("\n".join(" ".join(map(str, row)) for row in g_r_theta) + "\n")
                        txtFile.close()

                        print(f'\n    Done - NP_{str(npp)}/phi_{phir}/ar_{str(ar[j])}/Vr_{vr}/run_{l+1}\n')
                        del g_r_theta
                        
                    else:
                        print(f'{dataname} - Not found')