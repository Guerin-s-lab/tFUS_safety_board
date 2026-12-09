"""Pure Python port of the MBN (model-based neuronavigation) pre-calculation and planning code.

Port of github.com/bastpg/tFUS_neuronavigation (MATLAB: precalc_GUI, nav_GUI, Library, mSOUNDv03).
No MATLAB is needed. Array layout follows MATLAB so that result folders written by either side can be read:
volumes are (ny, nx, nz) (meshgrid layout, like `isosurface`), mSOUND fields are (nx, ny, nz).
Faces are 0-based in memory and 1-based in .mat files.
"""

ATLAS_INDICES = [10, 11, 12, 13, 17, 18, 26, 28, 49, 50, 51, 52, 53, 54, 58, 60]
ATLAS_LABELS = [
    "Left_Thalamus", "Left_Caudate", "Left_Putamen", "Left_Pallidum", "Left_Hippocampus",
    "Left_Amygdala", "Left_Accumbens_area", "Left_VentralDC", "Right_Thalamus", "Right_Caudate",
    "Right_Putamen", "Right_Pallidum", "Right_Hippocampus", "Right_Amygdala",
    "Right_Accumbens_area", "Right_VentralDC",
]

# Background acoustic values used by the original code (IT'IS database)
C_BRAIN = 1546.0
RHO_BRAIN = 1046.0
C_BONE = 3514.0
RHO_BONE = 1908.0
ALPHA_BRAIN = 0.5193
ALPHA_BONE = 4.7385
