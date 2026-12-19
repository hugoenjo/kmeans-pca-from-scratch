# K-means & PCA from Scratch

[![Tests](https://github.com/hugoenjo/kmeans-pca-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/hugoenjo/kmeans-pca-from-scratch/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.13-blue)

Unsupervised learning **from scratch in NumPy**: principal component analysis through the SVD, k-means with k-means++ initialization, and the metrics to judge clusters without labels (silhouette) and with them (adjusted Rand index). Everything is checked against scikit-learn and against the mathematical definitions, then used on handwritten digits and on a photo.

> **En resumen:** PCA (con la SVD) y k-means con inicialización k-means++, escritos en NumPy y comparados con scikit-learn. La varianza explicada de PCA coincide con scikit-learn hasta 1e-16, y 21 de los 64 componentes conservan el 90 % de la varianza de los dígitos manuscritos. K-means consigue prácticamente la misma inercia que scikit-learn (4553 frente a 4552). **20 tests** en GitHub Actions.

## Results

Dataset: scikit-learn's handwritten *digits* (1,797 images, 8×8 pixels = 64 features). **The labels are never used for fitting**, only to judge the clusters afterwards.

**K-means with k = 10, from scratch vs. scikit-learn** (mean over 10 seeds, 10 restarts each):

| | Inertia | Adjusted Rand index | Cluster accuracy* | Time |
|---|---|---|---|---|
| From scratch | 4553 ± 3 | 0.662 | 78.9 % | 0.5 s |
| scikit-learn | 4552 ± 0.1 | 0.668 | 79.3 % | 0.2 s |

*\*Each cluster is named after its most common digit; random clusters would score about 10 %.*

**PCA** matches scikit-learn's explained variance to within 1e-16. **21 of the 64 components keep 90 % of the variance** and 29 keep 95 %, so most pixels are redundant.

| How much variance each component keeps | The digits in two dimensions |
|---|---|
| ![Explained variance](results/figures/explained_variance.png) | ![PCA 2-D](results/figures/pca_2d.png) |

The first two components keep only 28.5 % of the variance, yet 0, 6, 4 and 2 already form visible groups; 1, 7 and 9 overlap.

![Reconstructions](results/figures/reconstructions.png)

With 2 components every digit becomes a blurry blob; with 10 most digits are recognizable; with 40 the reconstruction is almost exact (mean squared error 0.0009 on pixels in [0, 1]).

**What k-means finds on its own:**

![Centroids](results/figures/centroids.png)

The ten centroids are clean "average digits", but they are not one per class: **1 gets two clusters** (an upright 1 and a slanted 1 with a base) and **9 has no cluster of its own**: 145 of the 180 nines land in the same cluster as the 3s, whose right-hand strokes they share. K-means looks for compact blobs in pixel space, and that is not the same thing as "the 10 digits".

| Choosing k without labels | PCA before k-means (mean of 5 seeds) |
|---|---|
| ![Choosing k](results/figures/choosing_k.png) | <table><tr><th>PCA dims</th><th>ARI</th></tr><tr><td>2</td><td>0.392</td></tr><tr><td>5</td><td>0.554</td></tr><tr><td>10</td><td>0.650</td></tr><tr><td><b>20</b></td><td><b>0.671</b></td></tr><tr><td>30</td><td>0.665</td></tr><tr><td>64 (no PCA)</td><td>0.662</td></tr></table> |

The silhouette score peaks at **k = 9** (0.189), with k = 10 essentially tied (0.187): the data alone does not clearly say "ten groups", which agrees with the 9 ↔ 3 merge above. Reducing to 20 dimensions first gives the same clustering quality as the raw 64 pixels, with less noise and in less time.

**Does k-means++ matter?** 50 single runs (no restarts) per initialization:

| Dataset | Initialization | Mean inertia | Mean iterations |
|---|---|---|---|
| Digits, k = 10 | k-means++ | 4640 | 20.0 |
| | random points | 4641 | 21.1 |
| 25-blob grid, k = 25 | **k-means++** | **931** | **7.4** |
| | random points | 1381 | 11.0 |

![Initialization comparison](results/figures/init_comparison.png)

An honest result: on digits the initialization makes **no real difference** — the classes overlap, so every start ends in a similar local minimum. On 25 well separated blobs it matters a lot: random starts often put two centres in one blob and leave another blob without any, and Lloyd's algorithm cannot move a centre across empty space to fix that. k-means++ spreads the starting centres out, cutting the mean inertia by a third and converging in fewer iterations.

**Colour quantization** — k-means on the 273,280 pixels of a photo (fitted on a 10,000-pixel sample), each pixel replaced by its centroid colour:

![Colour quantization](results/figures/colour_quantization.png)

*All numbers come from `python -m unsupervised.experiment`; they are saved in [`results/metrics.json`](results/metrics.json). Times depend on the machine.*

## What is implemented

| Component | File | Details |
|---|---|---|
| PCA | `pca.py` | SVD of the centred data, deterministic signs, `n_components` as a count or a variance fraction, whitening, `inverse_transform` |
| K-means | `kmeans.py` | Lloyd's algorithm, k-means++ and random initialization, restarts (`n_init`), empty-cluster recovery, inertia history |
| Metrics | `metrics.py` | Silhouette score (vectorized), adjusted Rand index, contingency matrix, cluster accuracy |
| Experiment | `experiment.py`, `plots.py` | PCA analysis, choice of k, comparison with scikit-learn, initialization study, PCA + k-means, colour quantization |

scikit-learn is used **only** to load the datasets and as the reference to compare against.

## The maths in a few lines

**PCA.** Centre the data (X ← X − mean) and take its SVD, `X = U S Vᵀ`. The rows of `Vᵀ` are the principal axes, and the variance along axis *k* is `S_k² / (n − 1)` — the eigenvalues of the covariance matrix, without ever forming it. Projecting is `Z = X Vₖ`, reconstructing is `X̂ = Z Vₖᵀ + mean`.

**K-means** minimizes the inertia `Σᵢ ‖xᵢ − μ_c(i)‖²` by alternating two steps, each of which can only lower it:

```text
assign:  c(i) = argmin_j ‖xᵢ − μⱼ‖²        (nearest centre)
update:  μⱼ   = mean of the points with c(i) = j
```

All point-to-centre distances come from one matrix product, using `‖a − b‖² = ‖a‖² − 2 a·b + ‖b‖²`.

**k-means++** picks the first centre at random and each next one with probability proportional to `D(x)²`, the squared distance to the closest centre chosen so far, so new centres tend to land in regions nobody covers yet.

## Testing

20 unit tests, run on every push with GitHub Actions:

- **PCA:** explained variance and axes match scikit-learn (up to sign); components are orthonormal; the variance along each axis equals the covariance eigenvalue from `numpy.linalg.eigvalsh`; reconstruction with all components is exact; whitening gives unit variance; the main axis of correlated 2-D data is recovered.
- **K-means:** four separated blobs are recovered perfectly (ARI = 1); the inertia never increases between iterations; the reported inertia matches its definition; on digits the result is within 1 % of scikit-learn's inertia; k-means++ beats random starts on average; duplicate points and empty clusters do not break it.
- **Metrics:** silhouette and ARI match scikit-learn to 10+ decimal places; ARI does not depend on how clusters are named.

## Run it

```bash
git clone https://github.com/hugoenjo/kmeans-pca-from-scratch.git
cd kmeans-pca-from-scratch
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the experiments and regenerate all results and figures (about 40 seconds):

```bash
PYTHONPATH=src python -m unsupervised.experiment
```

Run the tests:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

On Windows PowerShell, run `$env:PYTHONPATH = "src"` first and drop the `PYTHONPATH=src` prefix.

Use the library directly:

```python
from unsupervised import KMeans, PCA, adjusted_rand_index
from unsupervised.data import digits

x, y = digits()
z = PCA(n_components=0.9).fit_transform(x)          # keep 90 % of the variance
model = KMeans(n_clusters=10, random_state=42).fit(z)
print(z.shape, model.inertia_, adjusted_rand_index(y, model.labels_))
```

## Project structure

```text
kmeans-pca-from-scratch/
├── src/unsupervised/
│   ├── pca.py
│   ├── kmeans.py
│   ├── metrics.py
│   ├── data.py
│   ├── plots.py
│   └── experiment.py
├── tests/
├── results/
│   ├── metrics.json
│   └── figures/
└── requirements.txt
```

## Qué aprendí

Que un algoritmo no supervisado encuentra lo que hay en los datos, no lo que yo espero: k-means junta la mayoría de los 9 con los 3 y parte los 1 en dos grupos, porque busca grupos compactos de píxeles y no "los 10 dígitos". También comprobé que k-means++ apenas cambia nada en los dígitos, pero reduce la inercia un tercio cuando los grupos están bien separados, así que si una mejora sirve o no depende del problema. Y que comparar cada resultado con scikit-learn y con la definición matemática (por ejemplo, los autovalores de la covarianza) es la forma más rápida de encontrar errores.

## Limitations and next steps

- scikit-learn uses *greedy* k-means++ (it tries several candidates for each new centre and keeps the best), which explains its slightly lower and steadier inertia. Adding that is a small change.
- The silhouette score builds the full n × n distance matrix: fine for 1,797 points, too much memory for 100,000.
- K-means assumes round clusters of similar size. Next steps: a **Gaussian mixture model** fitted with EM, and DBSCAN for clusters of arbitrary shape.

## Author

**Hugo Enjo** · [GitHub profile](https://github.com/hugoenjo)
