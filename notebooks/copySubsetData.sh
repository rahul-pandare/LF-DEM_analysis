#!/bin/bash
Copy a subet of data into a different folder

topdirr='/Volumes/rahul_2TB/rigid/mu_inf/NP_1000'
copydir='/Volumes/rahul_2TB/rigid/mu_inf/smallset'

for phi_int in $(seq 70 78); do
    phii=$(printf "%.2f" $(echo "scale=3; $phi_int / 100" | bc))
    workDir="${topdirr}/phi_${phii}/ar_1.4/Vr_0.5"

    if [ -d "$workDir" ]; then
        destDir="${copydir}/phi_${phii}/ar_1.4/Vr_0.5"
        mkdir -p "$destDir"
        cp -r "$workDir"/. "$destDir/"
        echo "Copied: $workDir -> $destDir"
    else
        echo "Skipping (not found): $workDir"
    fi
done

