# Data Reliability Scoring

Code for the paper:

**Data Reliability Scoring**
Yiling Chen, Shi Feng, Paul Kattuman, Fang-Yi Yu
arXiv:2510.17085

## Figure sources

Figure numbers below refer to [arXiv:2510.17085v2](https://arxiv.org/abs/2510.17085v2).
Cell numbers start at zero. The mappings use saved outputs in the
[archived notebooks](https://github.com/chen-lab-seas/Data-Reliability-Scoring/tree/1ca9ce8ca1f221a2601cb5824aeea0984071ab66/notebooks).
We compared the PNG files in the preprint source directly with the decoded PNGs
in the notebooks. These matches identify the saved figures without rerunning the experiments.

| Figure or table | Source | What the archived output shows |
| --- | --- | --- |
| Figures 2a, 2b and 3a | [synthetic_data_exp.ipynb](notebooks/synthetic_data_exp.ipynb), cell 0 | Categorical data, six policies and a plug-in Gram determinant. The three PNGs match exactly. |
| Figures 4a, 4b and 5 | [image_data_exp.ipynb](notebooks/image_data_exp.ipynb), cell 2 | Synthetic two-dimensional embeddings and convex hull area. The three PNGs match exactly. |
| Table 1 | [employment_data_exp.ipynb](notebooks/employment_data_exp.ipynb), cells 0–1 | The saved scores agree with the three reported values after rounding. |
| Appendix figures | [additional_synthetic_data_exp.ipynb](notebooks/additional_synthetic_data_exp.ipynb) | Partial matches and implementation differences are described below. |

The available notebook outputs do not establish the figure-generation procedures
for Figures 3b, 6 and 15–17.

## Synthetic embeddings and the separate CIFAR-10 example

Section 5.2 of v2 attributed Figures 4–5 to CIFAR-10. The three plots come from
the self-contained **third code cell** of `image_data_exp.ipynb`. Its saved PNGs
match `contrastive_system_p.png`, `contrastive_system_hamming.png` and
`contrastive_system_l2.png`, in that order.

- The cell draws 5,000 uniform labels from five classes. Each embedding is a point
  on the unit circle at angle `2πx/5` plus independent Gaussian noise with
  standard deviation 0.25 per coordinate. The data generator uses seed 123.
- The six policies include a row-similarity policy based on a separate random
  row-stochastic matrix. For each policy, the plotted corruption probability
  equals one minus the retention probability. It ranges from 0 to 0.40 in steps of 0.04.
- The score is the **area of the convex hull** of the means of the nonempty
  reported classes. Points show means and error bars show sample standard
  deviations over seeds 0 through 100. The Gram determinant ordering guarantees
  do not directly apply to hull area.

Cells 0–1 contain a separate CIFAR-10 example. Cell 0 trains a SimCLR ResNet-18
and extracts 10,000 normalized eight-dimensional embeddings. Cell 1 multiplies
these embeddings by ten and computes the eight-dimensional convex hull volume
of the reported-class centroids under random replacement only. It reports
sample standard deviations over 101 seeds. A linear-kernel Gram matrix of ten
class vectors in eight dimensions has rank at most eight, so its determinant
vanishes.

### Optional CIFAR-10 extension

[`image_protocol.py`](image_protocol.py) illustrates how six policies can be
applied to the CIFAR-10 embeddings. It was added separately and did not generate
any of the published plots. Its choices include seed 0, a fixed mixed-policy
matrix, cosine similarity of empirical class means, and 100 trials per condition.

To use this extension, save the arrays from cell 0 before running cell 2,
which assigns new values to the labels. In the notebook directory use
`import numpy as np` and `np.savez("features.npz", X=X, Y=Y)`. From the
repository root the command is

```bash
python image_protocol.py notebooks/features.npz > trials.csv
```

## Categorical experiment

In `synthetic_data_exp.ipynb`, cell 0 uses 4,000 observations in five classes
and generates a row-normalized random experiment matrix. The code uses seed 42.
The plug-in score is `det(C)²` for the square table of joint **frequencies**
of reports and observations. Figures 2 and 3a show means with approximate
95% confidence intervals (1.96 times the sample standard error) over 100 trials.

The mixed policy here and in the synthetic embedding experiment samples one
Dirichlet vector per row and fixes it across trials. With zero-based labels the
initial concentrations are

```text
a[i,j] = 1.2 + 23.8 I(i=j) + exp(-5 dist_ring(i,j)) + exp(j-i) + 5 I(j=0)
```

Each diagonal entry is then replaced by one plus the maximum of its row,
including the initial diagonal. These are the parameters in the code for
the matched figures.

Cell 1 is a separate comparison using 80 runs and six policies. It includes
a Ky Fan sum and omits KL divergence. Its `topd_volume` multiplies every
singular value of the centered, whitened residual matrix, so it vanishes
in exact arithmetic. Figure 6 uses a different comparison. Figure 3b plots
average Kendall–tau distances, whereas the sample-size cells in the additional
notebook count exact matches.

## Supplemental simulations

The following table records exact PNG matches in
`additional_synthetic_data_exp.ipynb` against v2. A match identifies a panel’s
source even when the implemented computation differs from the caption.

| Cells | Matching panels | Implementation |
| --- | --- | --- |
| 1–3 | Figures 8–10, panels a–c, respectively | Categorical observations, 10,000 samples, five classes. Cell 3 calls the delta routine from cell 1 despite defining a Gaussian routine. |
| 4–7 | Figures 11–14, panels a–c, respectively | Gaussian observations, 1,000 samples, four classes. Cells 4 and 6 draw replacements from 0–3 for labels 1–4. In cell 4 the score skips label zero, while cell 6 maps it to the last row. |
| 8–11 | Figures 9d, 10d, 11d and 14d, respectively | Sample sizes of 250, 500, 1,000, 2,000 and 4,000. Reversing the score array with `np.flip` changes the pairing of conditions and can change the ranking comparison. |

For panels a–c listed above, error bars are 1.96 standard errors over 1,000
trials. The Gaussian routines pair observations by position up to the smaller
class count and average their similarities. The paper’s plug-in estimator
uses all pairs with a common normalization. The saved Gaussian comparisons
therefore cannot establish the performance of that estimator. The matched
panel d outputs show exact-order comparisons with one standard error over
1,000 trials. Cell 11 uses noise levels 0.5 through 1.0 in steps of 0.1.

## Employment data

The notebook aligns 209 months of BLS CES employment estimates and Treasury
withholding deposits. It differences both series and places the 208 changes
into four quantile buckets per variable. For the resulting four-by-four
**count** table `C`, Table 1 reports `det(C)²`. Dividing by `208⁸` gives
the normalized plug-in score and preserves the ordering.

| CES vintage | Saved score, rounded to the nearest integer |
| --- | ---: |
| First release | 3,504,384 |
| One-month revision | 24,920,064 |
| Last available vintage | 33,918,976 |

The file `data/tri_000000_NSA.csv` contains CES vintages through January 2025.
The Treasury file `data/DTS_FedTaxDpst_20051003_20230213.csv` covers October 3,
2005 through February 13, 2023. The last monthly total is partial. The archived
outputs predate the notebook’s sample-size check.

## Using the notebooks

The numerical examples use NumPy, SciPy, pandas, Matplotlib and tqdm.
The CIFAR-10 training cell also uses PyTorch and torchvision. It downloads
CIFAR-10 and saves `simclr_model.pth` in the working directory. The synthetic
embedding cell can run independently of training. The employment notebook
expects the two CSV files in `../data/` relative to the notebook directory.

## Citation

```bibtex
@article{chen2025datareliability,
  title={Data Reliability Scoring},
  author={Chen, Yiling and Feng, Shi and Kattuman, Paul and Yu, Fang-Yi},
  journal={arXiv preprint arXiv:2510.17085},
  year={2025}
}
```
