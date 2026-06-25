#import sys
# path where supporting files exist
# sys.path.append('/Users/rahul/City College Dropbox/Rahul Pandare/CUNY/research/bidisperse_project/myLibrary/rigCalc')
# sys.path.append('/media/Linux_1TB/City College Dropbox/Rahul Pandare/CUNY/research/bidisperse_project/myLibrary/rigCalc')
# import myFunctions    # type: ignore
# import FilesGenerator # type: ignore

import rigCalc.myFunctions    as myFunctions     # type: ignore
import rigCalc.FilesGenerator as FilesGenerator  # type: ignore
import os
import glob

'''
Feb 6 2025
RVP

This script creates Frig, rig_*.dat files if missing and also rigPrime files if missing
The above mentioned files are required for snapshots
'''
outputVar = 'gamma'   # it can either be 't' or 'gamma' (check it in your parameters file)

npp = 1000
phi = [0.78] #, 0.71, 0.73, 0.75, 0.77]
ar  = [1.4]
vr  = ['0.5'] #, '0.5', '0.75']
run = 2

topDir   = '/Volumes/rahul_2TB/vrigid' #'/Volumes/rahul_2TB/michels_data/2D/sigma_100' #'/Volumes/rahul_2TB/vrigid'
frigFile = 'F_rig.txt' 
rigFile  = 'rig_*.dat'
override = True

for i, phii in enumerate(phi):
    phir = '{:.3f}'.format(phii) if len(str(phii).split('.')[1]) > 2 else '{:.2f}'.format(phii)
    for j, arj in enumerate(ar):
        for k, vrk in enumerate(vr):
            #for m in range(numRuns):
            #run = m+1
            datname  = f"{topDir}/NP_{npp}/phi_{phir}/ar_{arj:.1f}/Vr_{vrk}/run_{run}/"
            #datname  = f"{topDir}/phi_{phir}/"
            if os.path.exists(datname):
                rigPath  = glob.glob(f'{datname}{rigFile}')
                frigPath = f'{datname}{frigFile}'
                if (not os.path.exists(frigPath)) or override:
                    print('')
                    print(f'NP = {npp}, phi = {phir}, ar = {arj}, vr = {vrk}, run = {run}')
                    #print(f'NP = {npp}, phi = {phir}')
                    workingFileName = datname + '00_OngoingFileGenerator.txt'
                    # if os.path.exists(workingFileName):
                    #     print('  >> The files are being generated for this case  >>  SKIPPING')
                    # else:
                    workingFile = open(workingFileName, "w")       
                    workingFile.write('This is just a file to indicate that the some work is going on in this directory.\n')
                    workingFile.close()
                    t_SS = 0 #steadyStateTime.t_SS(i,j,k)
                    FilesGenerator.filesGeneratorOneRun(npp, phii, datname, t_SS, 't', makeMovies=False)
                    os.remove(workingFileName)
                else:
                    #print('  >> rigdity files already exist for this case  >>  SKIPPING')
                    print(f' >> rigdity files already exist - phi_{phir}/ar_{arj:.1f}/Vr_{vrk}/run_{run}')

                rigPrimeFile = f'{datname}rigPrime.txt'
                if (not os.path.exists(rigPrimeFile)) or override:
                    print('  >> The prime rigdity files being generated')
                    workingFileName = datname + '01_OngoingFileGenerator.txt'
                    workingFile = open(workingFileName, "w")       
                    workingFile.write('This is just a file to indicate that the prime rigidity files are being generated in this directory.\n')
                    workingFile.close()
                    myFunctions.myPrimeRigidClusters(datname)
                    os.remove(workingFileName)
                    print(f' >> prime rig file generated for - phi_{phir}/ar_{arj:.1f}/Vr_{vrk}/run_{run}')
                    #print(f' >> prime rig file generated for - phi_{phir}')
                else:
                    #print('  >> The prime rigdity files already exist for this case  >>  SKIPPING')
                    print(f' >> prime rigdity files already exist - phi_{phir}/ar_{arj:.1f}/Vr_{vrk}/run_{run}')
                    #print(f' >> prime rig file generated for - phi_{phir}')

            #else:
                #print(f'directory not found - {topDir}/NP_{npp}/phi_{phir}/ar_{arj:.1f}/Vr_{vrk}/run_{run}/')