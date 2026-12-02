#!/bin/bash
#SBATCH --job-name=p3-pilot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
set -euo pipefail
umask 077
cd "${NLP1_ROOT:?Set NLP1_ROOT to your checkout}"
: "${P3_PYTHON:?Set P3_PYTHON to the project Python executable}"
: "${P3_RESULTS_DIR:?Set P3_RESULTS_DIR to persistent results storage}"
: "${HF_HOME:?Set HF_HOME to your persistent private cache}"

# Translate the job arguments into the options in the notebook's setup cell.
export P3_STAGE="${1:-pilot}" PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
if (( $# )); then shift; fi
if [[ "$P3_STAGE" == inference ]]; then export P3_STAGE=pilot; fi
while (( $# )); do
    case "$1" in
        --allow-download) export P3_ALLOW_DOWNLOAD=1; shift ;;
        --stage) export P3_STAGE="$2"; shift 2 ;;
        --lock) export P3_LOCK="$2"; shift 2 ;;
        --adapter) export P3_ADAPTER="$2"; shift 2 ;;
        --review-csv) export P3_REVIEW_CSV="$2"; shift 2 ;;
        --ood-csv) export P3_OOD_CSV="$2"; shift 2 ;;
        --target-language) export P3_TARGET_LANGUAGE="$2"; shift 2 ;;
        --resume) export P3_RESUME="$2"; shift 2 ;;
        --glove) export P2_GLOVE_PATH="$2"; shift 2 ;;
        --originals) export P3_ORIGINALS="$2"; shift 2 ;;
        *) echo "Unknown notebook option: $1" >&2; exit 2 ;;
    esac
done
"$P3_PYTHON" -c 'import torch; assert torch.cuda.is_available(), "Missing CUDA allocation"'
mkdir -p "$P3_RESULTS_DIR/notebooks"
job_dir=$(mktemp -d "${TMPDIR:-/tmp}/p3-kernel-XXXXXXXX")
"$P3_PYTHON" -m ipykernel install --prefix "$job_dir" --name nlp1-project3
export JUPYTER_PATH="$job_dir/share/jupyter${JUPYTER_PATH:+:$JUPYTER_PATH}"
exec "$P3_PYTHON" -m nbconvert --to notebook --execute part3/project.ipynb \
    --ExecutePreprocessor.kernel_name=nlp1-project3 --ExecutePreprocessor.timeout=-1 \
    --output "project-${SLURM_JOB_ID:?}-${SLURM_RESTART_COUNT:-0}.ipynb" --output-dir "$P3_RESULTS_DIR/notebooks"
