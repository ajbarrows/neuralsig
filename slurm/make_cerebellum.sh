#!/bin/bash
#
# One-off: build the cerebellar cortex surfaces in resources/ used by the subcortical brain
# maps, from a FreeSurfer aseg volume.
#
#   bash make_cerebellum.sh ../resources/aseg.mgz ../resources
#
# Writes {Left,Right}-Cerebellum-Cortex.surf and .vtk to the output directory.

set -euo pipefail

ASEG_MGZ=$1
OUT_DIR=$2

module load freesurfer

# Left cerebellum cortex (label 8)
mri_tessellate "$ASEG_MGZ" 8 "$OUT_DIR/Left-Cerebellum-Cortex.surf"
mris_convert "$OUT_DIR/Left-Cerebellum-Cortex.surf" "$OUT_DIR/Left-Cerebellum-Cortex.vtk"

# Right cerebellum cortex (label 47)
mri_tessellate "$ASEG_MGZ" 47 "$OUT_DIR/Right-Cerebellum-Cortex.surf"
mris_convert "$OUT_DIR/Right-Cerebellum-Cortex.surf" "$OUT_DIR/Right-Cerebellum-Cortex.vtk"
