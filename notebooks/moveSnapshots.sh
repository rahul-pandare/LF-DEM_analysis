#!/bin/bash
# move snapshots of data into a different folder

topdirr='/Volumes/rahul_2TB/vrigid/NP_1000'
copydir='/Volumes/rahul_2TB/vrigid/snapshots'

for phiDir in "${topdirr}"/phi_0.7*/; do
    phii=$(basename "$phiDir" | sed 's/phi_//')

    for run in {1..4}; do
        workDir="${topdirr}/phi_${phii}/ar_1.4/Vr_0.5/run_${run}"

        if [ -d "$workDir" ]; then
            destDir="${copydir}/phi_${phii}/ar_1.4/Vr_0.5/run_${run}"
            mkdir -p "$destDir"

            [ -d "$workDir/snapshots" ]      && mv "$workDir/snapshots"      "$destDir/"
            [ -d "$workDir/some_snapshots" ] && mv "$workDir/some_snapshots" "$destDir/"

            echo "Moved snapshots for phi=${phii}/run_${run}"
        else
            echo "Skipping (not found): $workDir"
        fi
    done
done