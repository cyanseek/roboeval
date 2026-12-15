#!/usr/bin/env bash
# Source this file from rimcarry_libero in an activated Python environment.
# The caller sets LIBERO_ROOT to a clean checkout and LIBERO_CONFIG_PATH to
# an unused configuration directory outside it.
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless
export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYNPUT_BACKEND=dummy PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export PYTHONNOUSERSITE=1
if [[ -z "$LIBERO_ROOT" || -z "$LIBERO_CONFIG_PATH" ]]; then
    echo "Set LIBERO_ROOT and LIBERO_CONFIG_PATH first." >&2
    return 1
fi
export PYTHONPATH="$LIBERO_ROOT"
python sources.py
