# Pre-training, Scale, Encoding or Resolution? A Controlled Study of Frozen CNN Features for Texture Recognition

Code and per-split results for the paper of the same title (SCIA 2027 submission, anonymised for review).

The study holds everything fixed except one factor at a time (pre-training data, model size, local encoding, input resolution) and compares frozen CNN features on DTD, FMD and KTH-TIPS2-b. The best configuration, a frozen ConvNeXt-XXL (LAION-2B) with multi-stage Fisher vectors plus pooled features (FV+FC) at 512 px and a linear SVM, reaches **87.1 ± 0.7 %** on the 10 official DTD splits, with no fine-tuning and no hyper-parameter search.

## Contents

| Path | What it is |
|---|---|
| `texture_frozen_cnn_experiments.ipynb` | Full pipeline (Google Colab): data, FC / FV / FV+FC encoders, RADAM re-implementation, all experiments, tables and figures |
| `results/results.csv` | One row per split: accuracy, macro precision / recall / F1, timings, feature dimensions |
| `results/summary.csv` | Mean ± SD per configuration |
| `results/paired_tests.csv` | Paired t-tests and Wilcoxon tests over identical splits |
| `results/efficiency.csv` | Parameters, GMAC and per-image times |
| `results/dtd_per_class.csv` | Per-class accuracy on DTD |
| `predictions/*.zip` | Test-set predictions per split (`.npz` with `y` = true labels, `pred` = predicted labels, `scores` = SVM decision values) |
| `figures/` | Figures of the paper |

File names follow `{dataset}_{protocol}_{backbone}_{input size}_{encoder}_{K}_{split}`.

## Running

1. Open the notebook in Google Colab with a GPU runtime (an A100 was used).
2. Run cells 1–3 (setup, data, common functions). The datasets are downloaded from their official sources; they are not redistributed here.
3. Run cells 6–7 for the experiments (results are saved to Google Drive and finished splits are skipped on re-runs), then cell 10 for the tables and figures. Cell 10 alone reproduces all tables and figures from `results.csv` and the predictions, without a GPU.

Backbones are loaded from [timm](https://github.com/huggingface/pytorch-image-models); the exact model tags are listed in the notebook and in the paper.

## Datasets

- DTD: https://www.robots.ox.ac.uk/~vgg/data/dtd/ (10 official splits; training on train + val)
- FMD: https://people.csail.mit.edu/celiu/CVPR2010/FMD/
- KTH-TIPS2-b: https://www.csc.kth.se/cvap/databases/kth-tips/

Please follow each dataset's own terms of use.

## License

MIT (see `LICENSE`). The RADAM re-implementation follows the official RADAM code, which is MIT-licensed (Copyright (c) 2022 scabini); its notice is kept in the notebook.
