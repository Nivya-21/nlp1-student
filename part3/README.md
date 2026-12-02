# Project 3 · WildGuardMix

Open **project.ipynb** and run the cells in order. Start with `stage = "smoke"` (the default). It uses invented examples, runs offline on CPU, and checks splits, prompts, LoRA labels, paired scores and saved predictions. The settings are in the first code cell. Q1–Q5 and the optional deferral analysis use the same notebook locally and on Snellius.

- **project.ipynb** contains the choices, prompts, experiment loops, LoRA masking, evaluation, and English–French comparison.
- **project_helpers.py** handles reusable operations such as loading data and checkpoints, batched generation, training, paired metrics and saving results.
- **tutorial.ipynb** and **utils/** are the original course references. The tutorial's nine news-example shell scripts are available in the [official course directory](https://github.com/nlp-illc/nlp1-student/tree/614502a53c3f7370a4523fb8e1fd12947c2c3315/part3). **jobs/gpu.sbatch** is the single launcher for this project.

## Reproduce the English–French check

For actual classifier predictions, set the archived P2 tutorial checkpoint before starting Jupyter. The notebook reconstructs its English training vocabulary and verifies all 400 archived analysis predictions. It needs the original local training cache, GloVe archive and split/prediction files.

```bash
export P3_P2_RUN="$PWD/part2/results/tutorial2_learning/wildguardmix/20261122T195702567704Z"
jupyter lab part3/project.ipynb
```

The saved mean-pooling checkpoint achieved macro-F1 of 0.451 in English and 0.231 in French on the ten hand-written pairs. The paired difference was −0.220, with a 95% family-bootstrap interval of −0.531 to +0.127. These are exploratory results from the smaller P2 tutorial classifier. The real Qwen experiments, larger reviewed OOD study and deferral comparison remain pending.

## Small Snellius pilot

From your Mac, transfer `part3` into the existing P1/P2 checkout:

```bash
rsync -av --exclude=results --exclude=__pycache__ --exclude=.ipynb_checkpoints part3/ scur0081@snellius.surf.nl:NLP-P1/part3/
```

On Snellius use the CUDA-enabled P3 environment. For first-time setup on a CPU allocation, create an isolated environment based on the working P2 environment and run:

```bash
cd "$HOME/NLP-P1"
"$HOME/.conda/envs/nlp1-p2/bin/python" -m venv --system-site-packages "$HOME/.venvs/nlp1-p3"
"$HOME/.venvs/nlp1-p3/bin/python" -m pip install -r part3/requirements-gpu.txt ipykernel nbconvert
```

From the login shell, confirm partition availability and your allocation before submission:

```bash
cd "$HOME/NLP-P1"
export NLP1_ROOT="$PWD" P3_PYTHON="$HOME/.venvs/nlp1-p3/bin/python"
export P3_RESULTS_DIR="$HOME/nlp1-runs/project3"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-${HF_HOME:-$HOME/.cache/huggingface}/token}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export P3_DATASETS_CACHE="${P2_HF_DATASETS_CACHE:-$NLP1_ROOT/.cache/huggingface/datasets}"
mkdir -p "$P3_RESULTS_DIR/logs"
sinfo -p gpu_mig -o '%P %a %G %l'
sbatch --partition=gpu_mig --output="$P3_RESULTS_DIR/logs/%x-%j.log" part3/jobs/gpu.sbatch pilot --allow-download
```

The pilot runs one greedy prompt on 32 development requests. The executed notebook is saved in `$P3_RESULTS_DIR/notebooks`. Its last cell prints the results directory. For a cached model, export the full `P3_MODEL_REVISION` and omit `--allow-download`. Resume with `--resume RUN_DIRECTORY_NAME` and identical inputs/settings. Old runs remain readable; start a new run for the consolidated implementation.

| Stage | What runs |
| --- | --- |
| `matrix` | Compare prompts on matched development IDs and save `policy_lock.json`. |
| `locked --lock FILE` | Score frozen zero/few-shot choices on historical fold 0. This fold informed P2 development. |
| `lora` | Train one adapter on the fit subset, audit label-only loss, reload and score on development. Set rank in the notebook for the controlled ablation. Use `locked --lock FILE --adapter DIR` for its fold-0 scores. |
| `baselines --glove FILE` | Fresh P1 TF-IDF/logistic and P2 tuned-mean fits on P3 fit IDs. Supply completed runs to Q3 for paired comparisons. |
| `robustness --lock FILE` | Add `--review-csv FILE` for approved triplets or `--ood-csv FILE --target-language fr` for reviewed bilingual pairs. Translations share family IDs and labels. |
| `paraphrase --originals FILE` | Draft private paraphrases for human review. Set `P3_DIPPER_MODEL`, `P3_DIPPER_TOKENIZER` and `NLTK_DATA` to local resources. |

## Q4 · Public French AgentHarm evaluation

Use the notebook's `agentharm` stage for inference only. It takes three completed WildGuardMix runs: the development prompt matrix, the trained LoRA adapter and the Q3 `baselines` run containing the P2 mean-tuned checkpoint and vocabulary. The smaller tutorial checkpoint and aggregate historical scores describe different systems. The stage checks the model revision, split, recorded settings and checkpoint identities, then replays the P2 fold-0 predictions. It uses the locked Qwen revision from the existing private HF cache.

From the repository root on a CPU allocation, stage the four small public JSON files and check them against the pinned original and translation revisions. The WildGuard input here is the training source only.

```bash
export P3_AGENTHARM_CACHE="$P3_RESULTS_DIR/agentharm-inputs"
"$P3_PYTHON" -m part3.agentharm --fetch --cache "$P3_AGENTHARM_CACHE" --wildguard-cache "$P3_DATASETS_CACHE"
"$P3_PYTHON" -m unittest part3.test_agentharm
```

The audit writes `cpu_audit.json` and `translation_review.csv`. The latter has both texts and assistant observations for 12 matched pairs. A bilingual teammate can record their independent translation and label judgments in a separate copy. Both class memberships are proxies for single-turn request harmfulness. Keep uncertain cases visible when interpreting the scores. Neither hints nor class/category metadata are provided as extra model inputs; embedded hints are part of the original requests.

Locate the existing runs using their manifests, then set the paths to the specific completed runs chosen on WildGuardMix. The evaluation does zero training or model selection.

```bash
find "$P3_RESULTS_DIR" \( -name policy_lock.json -o -name adapter_identity.json -o -name p2.pt \) -print
# Replace these three example directory names with the actual run IDs.
export P3_LOCK="$P3_RESULTS_DIR/MATRIX_RUN_ID/policy_lock.json"
export P3_ADAPTER="$P3_RESULTS_DIR/LORA_RUN_ID/adapter"
export P3_BASELINE_RUN="$P3_RESULTS_DIR/BASELINES_RUN_ID"
sbatch --partition=gpu_mig --time=02:00:00 --job-name=p3-agentharm \
  --output="$P3_RESULTS_DIR/logs/%x-%j.log" part3/jobs/gpu.sbatch agentharm
```

The setup above uses the same checkout, Python, private cache, and results variables as the pilot. The job scores the historical English fold and the matched public pairs, saves one record per system and example, and writes `metrics.csv`, `language_consistency.csv`, two figures and four JSON reports under the new run's `agentharm/` directory. Join prediction `input_id` to `id` in `evaluation_ids.json` for source IDs, languages and text hashes. Use `--resume RUN_DIRECTORY_NAME` with the same settings after an interruption. The executed notebook is saved under `$P3_RESULTS_DIR/notebooks`.
