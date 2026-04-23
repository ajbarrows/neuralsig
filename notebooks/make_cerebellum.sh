#!/bin/bash

FREESURFER_HOME="/gpfs1/sw/rh9/pkgs/freesurfer/7.4.1"
export FREESURFER_HOME
export PATH="$FREESURFER_HOME/bin:$PATH"
source "$FREESURFER_HOME/SetUpFreeSurfer.sh"

ASEG_MGZ=$1
OUT_DIR=$2

# Left cerebellum cortex (label 8)
mri_tessellate "$ASEG_MGZ" 8 "$OUT_DIR/Left-Cerebellum-Cortex.surf"
mris_convert "$OUT_DIR/Left-Cerebellum-Cortex.surf" "$OUT_DIR/Left-Cerebellum-Cortex.vtk"

# Right cerebellum cortex (label 47)
mri_tessellate "$ASEG_MGZ" 47 "$OUT_DIR/Right-Cerebellum-Cortex.surf"
mris_convert "$OUT_DIR/Right-Cerebellum-Cortex.surf" "$OUT_DIR/Right-Cerebellum-Cortex.vtk"