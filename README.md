# G-Shuffle Simulation Project

This folder is organized as a PyCharm-friendly Python project.

## Layout

- `src/gshuffle/functions/`: reusable algorithm and training code.
- `src/gshuffle/data/`: MNIST loading and SBM sampler construction.
- `src/gshuffle/utilities/`: plotting, result saving, and experiment helpers.
- `simulations/`: one runnable file per simulation subsection in the paper.
- `results/`: generated JSON, NPZ, and PDF outputs.
- `Input/`: original notebook, paper, and figures.

## Running

Use PyCharm run configurations for the files in `simulations/`, or run from the terminal:

```bash
python3 simulations/01_basic_two_class.py --profile quick
```

Use `--profile paper` to run the paper-scale settings. Those runs can be expensive because
the original notebook uses many random-walk paths and long training horizons.

