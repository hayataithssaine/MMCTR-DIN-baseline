# MM-CTR Challenge: item embeddings and Deep Interest Network

Participation in the MM-CTR challenge (WWW 2025, EReL@MIR workshop): https://www.codabench.org/competitions/5372/
## Video presentation (2 min)
[Watch the video](https://drive.google.com/file/d/1t3256lKulGgusbwJcJpctwwXdhAq1UGY/view?usp=sharing)
## 1. Problem

Given a user history and a candidate micro-video, the model predicts the probability that the user clicks on it.
The data is MicroLens-1M_x2 (about 90K items). Each item has an identifier, tags, likes and views levels, and two
pre-extracted vectors: a BERT vector for the text (768 dimensions) and a CLIP vector for the image (1024 dimensions).
Models are compared with the AUC.

## 2. Method

![Architecture](mmctr_architecture_v2.png)

### 2.1 Item representation (Task 1)

For every item $i$, the BERT vector $b_i$ and the CLIP vector $c_i$ are L2-normalized separately, so that neither
modality dominates because of larger values. They are concatenated and reduced to 128 dimensions with PCA, then
rescaled by the global standard deviation:

$$x_i = \left[\frac{b_i}{\lVert b_i \rVert}\,;\,\frac{c_i}{\lVert c_i \rVert}\right] \in \mathbb{R}^{1792}, \qquad p_i = \frac{\mathrm{PCA}_{128}(x_i)}{\sigma} \in \mathbb{R}^{128}.$$

The vectors $p_i$ replace the column `item_emb_d128` of `item_info.parquet`. Nothing else in the data changes.

### 2.2 Deep Interest Network

Each item is encoded by concatenating three components of 32 dimensions: the item identifier embedding, the average
of its tag embeddings, and the multimodal vector $p_i$ projected by a linear layer $W \in \mathbb{R}^{32 \times 128}$:

$$e_i = \left[E_{id}(i)\,;\,\mathrm{Pool}(E_{tag}(i))\,;\,W p_i\right] \in \mathbb{R}^{96}.$$

The last item of the sequence is the target item $t$, and the previous ones (up to 64) form the history
$h_1,\dots,h_T$. A target-aware attention gives a weight to each history item according to its relevance to the target:

$$s_k = \mathrm{MLP}\left([e_t,\; e_k,\; e_t - e_k,\; e_t \odot e_k]\right), \qquad \alpha = \mathrm{softmax}(s), \qquad u = \sum_k \alpha_k\, e_k.$$

The attention MLP has two hidden layers (512 and 256 units, ReLU). The user interest $u$ is concatenated with the target
representation and the embeddings of the likes and views levels, which gives a vector $z \in \mathbb{R}^{256}$.
A multilayer perceptron (1024, 512, 256 units, BatchNorm, ReLU, dropout 0.1) followed by a sigmoid outputs the click
probability $\hat{y}$. The model has about 4.57 million trainable parameters.

### 2.3 Training and evaluation

The model is trained with the binary cross-entropy loss, the Adam optimizer (learning rate $10^{-3}$) and a batch size of
8192, using the FuxiCTR 2.3.10 library on a Kaggle GPU. The embedding dimension is 32 and the embedding regularizer is
$10^{-6}$. Early stopping monitors the validation AUC with a patience of 3 epochs, and the best checkpoint is kept.
AUC and logloss are computed on the validation set after every epoch and for the best checkpoint at the end.

## 3. Results

| Setup | Embedding dim | Validation AUC | Validation logloss |
|---|---|---|---|
| Baseline (provided embeddings) | 32 | 0.7597 | 0.4291 |
| Task 1 embeddings (L2 + PCA) | 32 | 0.7567 | 0.4315 |
| Provided embeddings | 64 | 0.7601 | 0.4279 |

The baseline reached an AUC of 0.7608 on the Codabench test set. Each setup was run once, so the differences are small
and not conclusive. The Task 1 embeddings did not improve on the provided ones.

## 4. Limitations and next steps

- One run per setup, and the validation set is used both to select the best epoch and to report the score.
- The Task 1 embeddings come from a single simple recipe (normalization and PCA).
- Next steps: PCA whitening, different weights for text and image, and embeddings learned from user sequences.

## Files

- `notebook.ipynb`: code (installation, data, embeddings, training, prediction)
- `mmctr_architecture_v2.png`: architecture figure
- `leaderboard.png`: Codabench screenshot
