# Multi-target stance detection in Pakistani political tweets

This repository contains the dataset and code for the paper:

> Zain Ul Abidin and Sohail Akhtar. *Multi-Target Stance Detection in Pakistani Political Discourse on Twitter: An Annotated Dataset and a Benchmark of Classical, Recurrent and Transformer Models.* Department of Computer Science, Bahria University, Islamabad.

## Dataset

`data/stance_labels.csv` has 3,617 English tweets about Pakistan's three largest political parties: Pakistan Muslim League (Nawaz) (PML-N), Pakistan Peoples Party (PPP) and Pakistan Tehreek-e-Insaf (PTI). The tweets were posted between 25 April 2023 and 7 February 2024, in the run-up to the general election of 8 February 2024. Three annotators labelled each tweet independently for its stance towards **each** of the three parties, giving 10,851 tweet–party labels.

| Column | Meaning |
|---|---|
| `tweet_id` | Tweet (post) ID on X/Twitter |
| `PMLNa1`, `PMLNa2`, `PMLNa3` | Stance towards PML-N from annotators 1, 2 and 3 |
| `PMLN` | Gold stance towards PML-N (majority vote) |
| `PPPa1` … `PPP` | The same for PPP |
| `PTIa1` … `PTI` | The same for PTI |

Labels: `0` = neutral, `1` = favour, `2` = against. The gold label is the majority vote of the three annotators. When all three disagree, it is neutral. See [ANNOTATION_GUIDELINES.md](ANNOTATION_GUIDELINES.md) for the full guidelines.

Gold label distribution:

| Party | Neutral | Favour | Against |
|---|---|---|---|
| PML-N | 2,656 | 239 | 722 |
| PPP | 2,698 | 752 | 167 |
| PTI | 2,898 | 651 | 68 |

Inter-annotator agreement (Fleiss' κ): PML-N 0.652, PPP 0.675, PTI 0.729.

### Getting the tweet text

Only tweet IDs and labels are released, in line with X's developer terms. To rebuild the text, look up (hydrate) the IDs through the X API and add a `full_text` column. Tweets that have since been deleted or made private cannot be recovered.

**Keep the rows in the same order.** The train/test splits are drawn from the rows in file order, so reordering or dropping rows changes the splits.

## Reproducing the experiments

Install Python 3.10 or newer, then:

```
pip install torch transformers tensorflow scikit-learn pandas openpyxl matplotlib
python code/run_all.py data/stance_with_text.csv results/baseline_results_5splits.csv
python code/run_transformers.py data/stance_with_text.csv results/transformer_results_5splits.csv 0,1,2,3,4
python code/fig.py data/stance_with_text.csv stance_distribution.pdf
```

Here `data/stance_with_text.csv` is `stance_labels.csv` with the added `full_text` column. All models use five stratified 80/20 splits (random seeds 0–4). `run_transformers.py` uses a GPU when one is available (about 40 minutes on an NVIDIA T4). It skips runs that are already in the output file, so it can be stopped and restarted.

The paper used a cleaned, lower-cased copy of the text. Scores on freshly hydrated tweets will therefore differ slightly from the published ones.

## Results

The `results/` folder has the per-split scores behind the paper's tables. Each row is one model, party and split, with accuracy, macro precision, recall and F1, and the per-class F1 scores.

| Model | PML-N | PPP | PTI |
|---|---|---|---|
| Majority class | 0.282 | 0.285 | 0.297 |
| Logistic regression (class-weighted) | 0.690 | 0.694 | 0.607 |
| BERT-base | 0.629 | 0.667 | 0.581 |
| RoBERTa-base | 0.678 | 0.749 | 0.580 |

Mean macro-F1 over five splits. The full table, with SVM, CNN, RNN, LSTM and GRU, is in the paper.

## License

The annotations, guidelines, code and results in this repository are released under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE) license. You may share and adapt them for any purpose, provided you give appropriate credit by citing the paper. The license does not cover the tweets themselves, which remain subject to X's terms.

## Citation

If you use this dataset, please cite the paper above. Full citation details will be added when it is published.
