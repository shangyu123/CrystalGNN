#!/usr/bin/env bash
# Run CrystalGNN commands with the correct ML environment and CUDA paths
export CUDA_PATH="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.1"
export CUDA_PATH_V13_1="$CUDA_PATH"
export PATH="$CUDA_PATH/bin:$PATH"
export KMP_DUPLICATE_LIB_OK=TRUE

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_DIR"
exec /d/Users/anaconda3/envs/ML/python.exe "$@"
