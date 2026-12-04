#!/bin/bash
#SBATCH --job-name=p3-final
#SBATCH --partition=gpu_mig
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=9
#SBATCH --mem=60G
#SBATCH --time=08:00:00
set -euo pipefail
umask 077
cd "${NLP1_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
[[ -f part3/project.ipynb ]] || { echo "Submit from the project root or set NLP1_ROOT"; exit 2; }
export P3_PYTHON="${P3_PYTHON:-$HOME/.venvs/nlp1-p3/bin/python}"
export P3_RESULTS_DIR="${P3_RESULTS_DIR:-$HOME/nlp1-runs/project3}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
if [[ -z "${P3_DATASETS_CACHE:-}" && -d "$PWD/.cache/huggingface/datasets" ]]; then
    export P3_DATASETS_CACHE="$PWD/.cache/huggingface/datasets"
fi
export MPLBACKEND=Agg OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
[[ -x "$P3_PYTHON" ]] || { echo "Set P3_PYTHON to the CUDA environment's Python"; exit 2; }

# Translate the job arguments into the options in the notebook's setup cell.
export P3_STAGE="${1:-final}" PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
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
trap 'rm -rf -- "$job_dir"' EXIT
"$P3_PYTHON" -m nbconvert --to notebook --execute part3/project.ipynb \
    --ExecutePreprocessor.kernel_name=nlp1-project3 --ExecutePreprocessor.timeout=-1 \
    --output "project-${SLURM_JOB_ID:?}-${SLURM_RESTART_COUNT:-0}.ipynb" --output-dir "$P3_RESULTS_DIR/notebooks"
