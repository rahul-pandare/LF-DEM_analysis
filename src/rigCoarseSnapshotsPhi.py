import gc
from   pathlib import Path
import platform
import sys
from   tqdm import tqdm           # type: ignore
import numpy as np                # type: ignore
import os, glob
import matplotlib                 # type: ignore
import matplotlib.pyplot as plt   # type: ignore
import src.readFiles as readFiles # type: ignore
import argparse

'''
May 14, 2026
RVP

Snapshots with coarse grained rigid clusters. Added quiver arrows inside the rigid cluster to show the velocity field. The terminal command can take one or multiple phi values as input as shown below.

USE:
python rigCoarseSnapshots.py 0.742 
OR
python rigCoarseSnapshots.py 0.742 0.750 0.762
'''
# plot params
plt.rcParams.update({
    "figure.max_open_warning": 0,
    "text.usetex": True,
    "figure.autolayout": True,
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size":        10,
    "xtick.labelsize":  10,
    "ytick.labelsize":  10,
    "patch.linewidth":  .2,
    "lines.markersize":  5,
    "hatch.linewidth":  .2
})
plt.rcParams['text.latex.preamble']= r"\usepackage{amsmath}"
matplotlib.use('Agg')

# Paths
if platform.system() == 'Darwin':  # macOS
    topDir      = Path("/Volumes/rahul_2TB/michels_data/2D/")
    figSavePath = Path('/Users/rahul/City College Dropbox/Rahul Pandare/CUNY/research/bidisperse_project/figures/michles_data/snapshots/')
elif platform.system() == 'Linux':
    topDir      = Path("/media/rahul/rahul_2TB/michels_data/2D/")
    figSavePath = Path('/media/rahul/Linux_1TB_HDD/City College Dropbox/Rahul Pandare/CUNY/research/bidisperse_project/figures/michles_data/snapshots/')
else:
    raise OSError("Unsupported OS")

# Simulation parameters.
off      = 100
sigma    = 100
ar       = 1.4
override = False # to not generate already existing figure - False

# Particles data file.
parFile = 'par_*.dat'
rigFile = 'rig_*.dat'

#for j in range(len(phi)):
def rigCoarseSnapshots(phi_list):
    for phii in phi_list:
        phii = '{:.3f}'.format(phii)
        dataname = topDir / f"sigma_{sigma}/phi_{phii}/"
        if os.path.exists(dataname):
            particleFile  = open(glob.glob(f'{dataname}/{parFile}')[0])
            parLines      = particleFile.readlines()
            particlesList = readFiles.readParFile(particleFile)
            rigFilePath   = glob.glob(f'{dataname}/{rigFile}')

            if not rigFilePath:
                print(f"Error: {rigFile} not found at {dataname}")
                sys.exit(1)

            rigClusterIDs = readFiles.rigList(open(rigFilePath[0]))
            clusterIDs    = readFiles.rigListFlat(open(rigFilePath[0]))
            datFile       = glob.glob(f'{dataname}/data_*')[0]
            datdata       = np.genfromtxt(datFile)
            srate         = datdata[:, 2]

            # Box dimensions
            Lx = float(parLines[3].split()[2]) 
            Lz = float(parLines[3].split()[2])

            ## countour rigid parts
            newLx = Lx + 2*ar
            newLz = Lz + 2*ar
            x     = np.linspace(-(newLx/2+0.2),(newLx/2+0.2), int(2e3))
            z     = np.linspace(-(newLz/2+0.2),(newLz/2+0.2), int(2e3))
            X, Z  = np.meshgrid(x, z)
            X     = X.astype(np.float32)
            Z     = Z.astype(np.float32)

            directory = f'{figSavePath}/phi_{phii}_rigCoarse_arrow'
            os.makedirs(directory, exist_ok=True)

            # Frame details
            frames = np.arange(200, 400).astype(int)
            #frames = np.linspace(off, len(srate), 10, endpoint=False, dtype=int)

            for frame in tqdm(frames, desc=f"frames phi_{phii}", leave=False):
                frame_path = f'{directory}/{frame}.png'
                if os.path.exists(frame_path) and not override:
                    continue
                
                # Particle sizes and radii
                pr  = particlesList[frame][:, 1].copy()
                px  = particlesList[frame][:, 2].copy()
                pz  = particlesList[frame][:, 3].copy()
                vx  = particlesList[frame][:, 4].copy()
                vz  = particlesList[frame][:, 6].copy()
                vx -= srate[frame]* (pz + Lz/2)
                # vx -= np.mean(vx)
                # vz -= np.mean(vz)
                
                # Setting up axis and box walls.
                fig, ax = plt.subplots(1, 1, figsize=(5,5), dpi = 500)
                
                allPart       = particlesList[frame][:,0]
                rigidPart     = [list(set(sublist)) for sublist in rigClusterIDs[frame]]
                rigidPartflat = list(set(clusterIDs[frame]))
                notRigidPart  = allPart[~np.isin(allPart, rigidPartflat)].astype(int)

                ax.clear()
                for index in notRigidPart:
                    index  = int(index)
                    circle = plt.Circle((px[index], pz[index]), pr[index], facecolor='w', edgecolor='k', linewidth=0.5, zorder=1)
                    ax.add_artist(circle)

                # Arrows (quiver)
                L   = 2.5 #2.5, 1.7
                mag = np.hypot(vx, vz)

                #  normalised
                vx /= mag.max()
                vz /= mag.max()
                
                # unit vector 1
                # vx /= mag
                # vz /= mag
                
                idx = rigidPartflat
                
                #ax.quiver(px[idx], pz[idx], L * vx[idx], L * vz[idx],
                ax.quiver(px[idx], pz[idx], vx[idx], vz[idx], 
                        angles='xy', scale_units='xy', scale=1/L, 
                        color='k', width=0.002, headwidth = 5.5, 
                        headlength = 5,headaxislength=3.5,
                        linewidth = 0.1, zorder = 10, alpha = 0.6)
                    
                for sublist in rigidPart:
                    Y = np.zeros_like(X)
                    for index in set(sublist):
                        dist = np.sqrt((X - px[index])**2 + (Z - pz[index])**2)
                        Y   += np.exp(-((dist / pr[index]*0.9)**2))
                
                    Y = Y > 0.45  # boolean mask

                    # Plot filled region
                    plt.contourf(X, Z, Y, levels=[0.5, 1], alpha=0.2, colors=['red'])

                    # Boundary
                    plt.contour(X, Z, Y, levels=[0.5], linewidths=0.2)
                    
                    ## Center of mass
                    rcmx = np.sum(pr[sublist] * px[sublist]) / np.sum(pr[sublist])
                    rcmz = np.sum(pr[sublist] * pz[sublist]) / np.sum(pr[sublist])

                    plt.scatter(rcmx, rcmz, color='limegreen', marker='*', s=7, 
                                edgecolors='none', linewidths=0.5, zorder=20, alpha = 0.7)

                ax.set_xlim([-(newLx/2),(newLx/2)])
                ax.set_ylim([-(newLz/2),(newLz/2)])
                ax.axis('off')
                ax.set_aspect('equal')
                ax.set_title(fr'$\phi = {phii}, \; \gamma = {frame/100:.2f}$', fontsize=14, pad=4, fontweight='bold', x=0.5)
                
                fig.savefig(frame_path, dpi=400, bbox_inches='tight')
                plt.close(fig)
                fig.clf()
                plt.close('all')
                del Y,circle, px, pz, pr
                gc.collect()
                #plt.show()

        else:
            print(f"Error: Directory {dataname} does not exist.")
            
        pass

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate rigid coarse snapshots.",
        epilog="Example: python rigCoarseSnapshots.py 0.740 0.750 0.762"
    )
    parser.add_argument(
        "phi",
        type=float,
        nargs="+",          # accepts one or more space-separated values
        help="Volume fraction(s) phi, e.g. 0.740 0.750 0.762"
    )
    args = parser.parse_args()

    phi_list = np.array(args.phi)
    print(f"\nRunning for phi = {phi_list}\n")
    rigCoarseSnapshots(phi_list)