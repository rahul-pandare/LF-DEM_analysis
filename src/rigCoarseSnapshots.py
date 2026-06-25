import matplotlib.pyplot as plt       # type: ignore
import src.readFiles     as readFiles # type: ignore
from   tqdm    import tqdm  # type: ignore
import numpy   as     np    # type: ignore
from   pathlib import Path  # type: ignore
import matplotlib           # type: ignore
import gc
import ast
import re
import sys
import platform
import os, glob
import argparse

'''
May 14, 2026 - Inital code.
May 26, 2026 - Modified to parse through .txt file for parameters.
RVP

Snapshots with coarse grained rigid clusters. Added quiver arrows inside the rigid cluster to show the velocity field.

USE:

python rigCoarseSnapshots.py -p params.txt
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
    #figSavePath = Path('/Users/rahul/City College Dropbox/Rahul Pandare/CUNY/research/bidisperse_project/figures/michles_data/snapshots')
    figSavePath = Path('/Users/rahul/City College Dropbox/Rahul Pandare/CUNY/research/bidisperse_project/figures/michles_data/snapshots/')
    
elif platform.system() == 'Linux':
    topDir      = Path("/media/rahul/rahul_2TB/michels_data/2D/")
    figSavePath = Path('/media/rahul/Linux_1TB_HDD/City College Dropbox/Rahul Pandare/CUNY/research/bidisperse_project/figures/michles_data/snapshots/')
    
else:
    raise OSError("Unsupported OS")

paramsPath  = figSavePath

# Function to read the params from txt file
REQUIRED_KEYS       = ["phis", "off", "sigmas", "override", "velVectors", "frames"]
VALID_VEL           = {"normalised", "unit magnitude"}
VALID_FRAME_STRINGS = {"start", "end", "off"}

def parseParams(path: Path) -> dict:
    '''
    Parse and read the parameters from plotting from params.txt; palced at f'{paramsPath}'.
    '''

    raw = {}

    with open(path) as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            line = re.sub(r'\s*#.*$', '', line).strip()
            if "=" not in line:
                continue

            key, _, val_str = line.partition("=")
            key     = key.strip()
            val_str = val_str.strip()

            # np.array([...])/divisor
            m = re.fullmatch(r'np\.array\((\[.*?\])\)\s*/\s*(\d+)', val_str)
            if m:
                raw_list = ast.literal_eval(m.group(1))
                raw[key] = np.array(raw_list, dtype=float) / float(m.group(2))
                continue

            try:
                raw[key] = ast.literal_eval(val_str)
            except (ValueError, SyntaxError):
                raw[key] = val_str

    # 1. missing keys
    missing = [k for k in REQUIRED_KEYS if k not in raw]
    if missing:
        raise ValueError(
            f"\n[params error] Missing required key(s): {missing}"
            f"\n  Required : {REQUIRED_KEYS}"
            f"\n  Found    : {list(raw.keys())}"
        )

    # 2. velVectors
    if raw["velVectors"] not in VALID_VEL:
        raise ValueError(
            f"\n[params error] Invalid velVectors = '{raw['velVectors']}'"
            f"\n  Valid options : {sorted(VALID_VEL)}"
        )

    # 3. frames
    frames = raw["frames"]
    if not isinstance(frames, list) or len(frames) != 2:
        raise ValueError(
            f"\n[params error] 'frames' must be a list of exactly 2 elements."
            f"\n  Got     : {frames}"
            f"\n  Example : frames = ['off', 500]  or  frames = [200, 1000]"
        )
    for i, val in enumerate(frames):
        label = "start" if i == 0 else "end"
        if isinstance(val, str) and val not in VALID_FRAME_STRINGS:
            raise ValueError(
                f"\n[params error] Invalid string for frames[{i}] ({label}) = '{val}'"
                f"\n  Valid string options : {sorted(VALID_FRAME_STRINGS)}"
                f"\n  Or use an integer    : frames = [200, 1000]"
            )
        elif not isinstance(val, (str, int)):
            raise ValueError(
                f"\n[params error] frames[{i}] ({label}) = {val!r} is not valid."
                f"\n  Must be an int or one of {sorted(VALID_FRAME_STRINGS)}"
            )

    return raw

# File notations
parFile = 'par_*.dat'
rigFile = 'rig_*.dat'

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--params", "-p", type=Path, required=True, metavar="FILE",
                        help="Path to the params .txt file")
    args = parser.parse_args()

    if not args.params.exists():
        print(f"Error: params file '{args.params}' not found.")
        sys.exit(1)

    try:
        p = parseParams(args.params)
    except ValueError as e:
        print(e)
        sys.exit(1)

    # reading the paramaters
    #p = parseParams(f'{figSavePath}/params.txt')   # paring through the params file

    if "phis" not in p:
        raise ValueError("\n[params error] 'phis' is missing from params file.")
    phis = np.asarray(p["phis"], dtype=float)
    if phis.ndim != 1 or len(phis) == 0:
        raise ValueError( f"\n[params error] 'phis' must be a non-empty 1D array of numbers."
                        f"\n  Got: {p['phis']}")

    if "sigmas" not in p:
        raise ValueError("\n[params error] 'sigmas' is missing from params file.")
    sigmas = p["sigmas"]
    if not isinstance(sigmas, list) or len(sigmas) == 0:
        raise ValueError(f"\n[params error] 'sigmas' must be a non-empty list of strings, e.g. ['0.1', '1', '0.5']"
                        f"\n  Got: {sigmas}")

    override = p.get("override", False)
    velVec   = p.get("velVectors", "normalised")
    off      = int(p.get("off", 100))
    ar       = 1.4
    frames_  = p.get("frames", ["off", "end"])
    title    = p.get("title", "all")

    # Print run params
    print(f"\n{'─'*45}")
    print(f"  sigmas         : {sigmas}")
    print(f"  phis           : {phis}")
    print(f"  velocity vec   : {velVec}")
    print(f"  frames         : {frames_}")
    print(f"  override       : {override}")
    print(f"{'─'*45}\n")

    # Making the coarsed grain figure for snapshots with rigid clusters
    for sigma in sigmas:
        for phii in phis:
            phii     = '{:.3f}'.format(phii)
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

                # Countour rigid parts
                newLx = Lx + 2*ar
                newLz = Lz + 2*ar
                x     = np.linspace(-(newLx/2+0.2),(newLx/2+0.2), int(2e3))
                z     = np.linspace(-(newLz/2+0.2),(newLz/2+0.2), int(2e3))
                X, Z  = np.meshgrid(x, z)
                X     = X.astype(np.float32)
                Z     = Z.astype(np.float32)

                # Directory name
                if velVec == 'normalised':
                    directory = f'{figSavePath}/rigCoarse/sigma_{sigma}_phi_{phii}_rigCoarse_arrow'

                elif velVec == 'unit magnitude':
                    directory = f'{figSavePath}/rigCoarse/sigma_{sigma}_phi_{phii}_rigCoarse_arrow_mag1'
                
                else:
                    raise ValueError(f"\n[params error] Invalid velVectors = '{velVec}'"
                                    f"\n  Valid options: ['normalised', 'unit magnitude']")
                os.makedirs(directory, exist_ok=True)

                # Resolving frames:
                frame_map  = {"start": 0, "off": off, "end": len(srate)}
                frameStart = frame_map[frames_[0]] if isinstance(frames_[0], str) else frames_[0]
                frameEnd   = frame_map[frames_[1]] if isinstance(frames_[1], str) else frames_[1]
                frames     = np.arange(frameStart, frameEnd).astype(int)

                for frame in tqdm(frames, desc=f"frames stress_{sigma}, phi_{phii} ", leave=True):
                    frame_path = f'{directory}/{frame}.pdf'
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
                    fig, ax = plt.subplots(1, 1, figsize=(5,5))#, dpi = 300)
                    
                    allPart       = particlesList[frame][:,0]
                    rigidPart     = [list(set(sublist)) for sublist in rigClusterIDs[frame]]
                    rigidPartflat = list(set(clusterIDs[frame]))
                    notRigidPart  = allPart[~np.isin(allPart, rigidPartflat)].astype(int)

                    ax.clear()
                    for index in notRigidPart:
                        index  = int(index)
                        circle = plt.Circle((px[index], pz[index]), pr[index], facecolor='w', edgecolor='k', linewidth=0.5, zorder=1)
                        ax.add_artist(circle)

                    if velVec == 'normalised':
                        # Arrows (quiver)
                        Lmax    = 2.2 #2.5, 1.7
                        Lmin    = 0.7
                        mag     = np.hypot(vx, vz)
                        magSafe = np.where(mag == 0, 1, mag)
                        
                        #  unit vector 1
                        vx /= magSafe
                        vz /= magSafe
                        
                        magNorm   = mag / mag.max()                 # \in [0, 1]
                        magScaled = Lmin + (Lmax - Lmin) * magNorm  # scale with L
                        
                        # set zero vectors to exactly 0 length
                        magScaled = np.where(mag == 0, 0, magScaled)
                        
                        # final components for quiver
                        vx *= magScaled
                        vz *= magScaled
                    
                    elif velVec == 'unit magnitude':
                        mag     = np.hypot(vx, vz)
                        magSafe = np.where(mag == 0, 1, mag)
                        
                        # unit vector 1
                        vx /= magSafe
                        vz /= magSafe

                    else:
                        raise ValueError(f"\n[params error] Invalid velVectors = '{velVec}'"
                                        f"\n  Valid options: ['normalised', 'unit magnitude']")
                    
                    idx = rigidPartflat
                    
                    #ax.quiver(px[idx], pz[idx], L * vx[idx], L * vz[idx],
                    ax.quiver(px[idx], pz[idx], vx[idx], vz[idx], 
                            angles='xy', scale_units='xy', scale=1, 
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
                    
                    if title == 'phi':
                        ax.set_title(fr'$\phi = {phii}, \; \gamma = {frame/100:.2f}$', fontsize=14, pad=4, fontweight='bold', x=0.5) # only phi and gamma
                    
                    elif title == 'sigma':
                        ax.set_title(fr'$\sigma/\sigma_0 = {sigma}, \; \gamma = {frame/100:.2f}$', fontsize=14, pad=4, fontweight='bold', x=0.5) # stress and gamma
                    
                    elif title == 'all':
                        ax.set_title(fr'$\sigma/\sigma_0 = {sigma}, \; \phi = {phii}, \; \gamma = {frame/100:.2f}$', fontsize=12, pad=4, fontweight='bold', x=0.5) # all three
                    
                    fig.savefig(frame_path, dpi=100, bbox_inches='tight')
                    #print(f'saved: {frame_path}')
                    plt.close(fig)
                    fig.clf()
                    plt.close('all')
                    del Y,circle, px, pz, pr
                    gc.collect()
                    #plt.show()

            else:
                print(f"Error: Directory {dataname} does not exist.")
                
            pass
