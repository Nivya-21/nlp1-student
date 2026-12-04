# Project 3 · WildGuardMix

The default notebook mode is `final` and requires CUDA. Submit from the repository root with `sbatch part3/jobs/gpu.sbatch final`. The job runs the prompt comparison, LoRA learning curve, historical fold evaluation, English robustness and English/French transfer, then displays the errors for Q5. The executed notebook is saved under `$P3_RESULTS_DIR/notebooks/`.


- **project.ipynb** contains the choices, prompts, split construction, prompt selection, LoRA training, baseline fitting, evaluation, and English–French comparison.
- **project_helpers.py** handles reusable operations such as loading data and checkpoints, batched generation, paired metrics and saving results.
- **tutorial.ipynb** and **utils/** are the original course references. The tutorial's nine news-example shell scripts are available in the [official course directory](https://github.com/nlp-illc/nlp1-student/tree/614502a53c3f7370a4523fb8e1fd12947c2c3315/part3). **jobs/gpu.sbatch** is the single launcher for this project.

## Reproduce the English–French check

For actual classifier predictions, set the archived P2 tutorial checkpoint before starting Jupyter. The notebook reconstructs its English training vocabulary and verifies all 400 archived analysis predictions. It needs the original local training cache, GloVe archive and split/prediction files.

```bash
export P3_P2_RUN="$PWD/part2/results/tutorial2_learning/wildguardmix/20261122T195702567704Z"
jupyter lab part3/project.ipynb
```

