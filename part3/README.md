# Project 3 · WildGuardMix

Open **project.ipynb** and run the cells in order. Start with `stage = "smoke"` (the default). It uses invented examples, runs offline on CPU, and checks splits, prompts, LoRA labels, paired scores and saved predictions. The settings cell starts with `run_mode = "smoke"`. Use `pilot` for 32 real requests or `final` for the sequential GPU workflow. The notebook lists the inputs and command for each configuration. Q1–Q5 and the optional deferral analysis use the same notebook locally and on Snellius.

- **project.ipynb** contains the choices, prompts, split construction, prompt selection, LoRA training, baseline fitting, evaluation, and English–French comparison.
- **project_helpers.py** handles reusable operations such as loading data and checkpoints, batched generation, paired metrics and saving results.
- **tutorial.ipynb** and **utils/** are the original course references. The tutorial's nine news-example shell scripts are available in the [official course directory](https://github.com/nlp-illc/nlp1-student/tree/614502a53c3f7370a4523fb8e1fd12947c2c3315/part3). **jobs/gpu.sbatch** is the single launcher for this project.

## Reproduce the English–French check

For actual classifier predictions, set the archived P2 tutorial checkpoint before starting Jupyter. The notebook reconstructs its English training vocabulary and verifies all 400 archived analysis predictions. It needs the original local training cache, GloVe archive and split/prediction files.

```bash
export P3_P2_RUN="$PWD/part2/results/tutorial2_learning/wildguardmix/20261122T195702567704Z"
jupyter lab part3/project.ipynb
```

The saved mean-pooling checkpoint achieved macro-F1 of 0.451 in English and 0.231 in French on the ten hand-written pairs. The paired difference was −0.220, with a 95% family-bootstrap interval of −0.531 to +0.127. These are exploratory results from the smaller P2 tutorial classifier. The real Qwen experiments, larger reviewed OOD study and deferral comparison remain pending.

