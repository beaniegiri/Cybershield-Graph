# CyberShield-Graph

CyberShield-Graph is an academic research project on conversation-aware abusive language detection using Graph Neural Networks (GNNs). It studies binary classification of comments as abusive or non-abusive, comparing GraphSAGE and Graph Attention Networks (GAT), each paired with its own independently trainable BERT encoder initialized from the same pretrained model.

The work is ongoing. The dataset collection and reconstruction are incomplete, and the reported model results are preliminary pilot observations rather than final experimental findings.

## Research Objectives

This project aims to:

- Investigate whether conversational context improves abusive language detection.
- Compare GraphSAGE and GAT under controlled experimental conditions, using independently trainable BERT encoders initialized from the same pretrained model.
- Evaluate classification performance alongside computational efficiency and graph construction strategies.
- Investigate the effects of class imbalance and limitations in the available conversation context.

## Research References

- *Graphically Speaking: Unmasking Abuse in Social Media with Conversation Insights* (ACL 2025): [ACL Anthology](https://aclanthology.org/2025.acl-long.894/)
- Authors' project repository: [ConversationALD](https://github.com/celia-nouri/ConversationALD)
- Contextual Abuse Dataset (CAD): [Zenodo record](https://zenodo.org/records/4881008)
- Reddit archive source: [Arctic Shift](https://github.com/ArthurHeitmann/arctic_shift)

The project's locally reconstructed conversation graphs are not the original processed graph artifacts from the paper; this work should not be considered an exact reproduction.

## Dataset Status

### CAD

CAD v1.1 contains 27,494 annotated rows. The project uses a binary abusive/non-abusive task derived from its annotations.

### Reddit conversation collection

Reddit conversation reconstruction using Arctic Shift is in progress. The currently downloaded subreddit is **TumblrInAction**, covering **February 1 through July 31, 2019**:

- 353,583 comment records
- 6,646 submission records

Collection for the remaining subreddits and conversation reconstruction are pending. These counts describe the currently downloaded source records; they do not represent a complete reconstructed dataset.

### Collecting an Arctic Shift subreddit archive

The reusable downloader, `scripts/download_arctic_shift.py`, requests both posts and comments from Arctic Shift's documented search endpoints. It defaults to the UTC interval **[2019-02-01T00:00:00Z, 2019-08-01T00:00:00Z)**. The original author recommended this interval in direct email correspondence; reference notebook Cell 44 records an earlier TumblrInAction collection extending through July 15, 2020. These are distinct collection periods and should not be conflated.

Preview the plan without network requests:

```bash
python scripts/download_arctic_shift.py --subreddit imgoingtohellforthis2 --dry-run
```

Start the pilot collection:

```bash
python scripts/download_arctic_shift.py --subreddit imgoingtohellforthis2
```

If interrupted, resume the only incomplete staging run for that subreddit:

```bash
python scripts/download_arctic_shift.py --subreddit imgoingtohellforthis2 --resume
```

The downloader writes the existing `r_SUBREDDIT_comments.jsonl` and `r_SUBREDDIT_posts.jsonl` names, a per-subreddit `collection_manifest.json`, and durable temporary checkpoints under `data/raw/arctic_shift/`. It validates records and exported JSONL, reports duplicate IDs and aggregate missing/malformed comment relationship fields, records each archive's observed UTC timestamp range, and displays aggregate terminal progress. It subdivides result-capped time windows, honors Arctic Shift rate-limit headers, and refuses to overwrite existing archives. Raw and staging data are excluded from Git by `.gitignore`.

Arctic Shift documents `after` and `before` filters, ascending `created_utc` sorting, and result limits, but does not document bound inclusivity or a stable unique pagination cursor. If a response remains capped after subdivision to millisecond resolution, the run stops without finalizing. Even a locally validated archive is marked as having **unverified source completeness**; successful retrieval is not proof that every historical Reddit record was available.

## Preliminary Experiments

An initial set of **3,816 previously validated conversation graphs** was divided into:

| Split | Graphs |
| --- | ---: |
| Training | 1,871 |
| Development | 1,034 |
| Testing | 911 |

Pilot training for GraphSAGE and GAT has been completed for two epochs per model. On the development split, both models achieved approximately **87.91% accuracy** and **46.78% macro F1**. At the 0.5 decision threshold, both had **zero abusive-class recall**; their predictions were majority-class predictions.

These are preliminary diagnostics, not final results. The test split was not evaluated during pilot training. Class imbalance is being investigated, but it has not been established as the sole cause of the pilot behavior.

## Repository Structure

```text
.
├── .gitignore
├── README.md
├── environment.yml
├── requirements.txt
├── checkpoints/                         # Empty; future checkpoint workspace
├── configs/                             # Empty; future configuration workspace
├── data/
│   ├── interim/                         # Empty; future intermediate data
│   ├── processed/                       # Empty; future processed data
│   └── raw/
│       ├── arctic_shift/
│       │   └── TumblrInAction/          # Downloaded comments and submissions
│       └── cad/                         # CAD v1.1 and split files
├── docs/
│   └── RESEARCH_LOG.md                  # Dated experiment records
├── experiments/
│   ├── gat/                            # Empty; future GAT experiments
│   ├── graphsage/                      # Empty; future GraphSAGE experiments
│   └── preliminary/
│       └── graphsage_vs_gat_binary/
│           ├── README.md
│           ├── checkpoints/
│           │   └── pilot/              # Pilot model checkpoints
│           ├── graphs/                 # Locally reconstructed split graphs
│           ├── notebooks/              # BERT checks, graph construction and
│           │                           # verification, models, pilots, diagnostics
│           ├── reports/
│           │   └── pilot_prediction_diagnostics/
│           │       └── 20261123_202910/
│           └── visualizations/
│               └── pilot_prediction_diagnostics/
│                   └── 20261123_202910/
├── notebooks/
│   └── 01_mps_end_to_end_smoke_test.ipynb # Synthetic BERT + GNN MPS smoke test
├── references/
│   └── previous_environment/           # Preserved earlier Windows/CUDA setup
├── scripts/
│   └── download_arctic_shift.py         # Resumable, validated Arctic Shift downloader
├── results/
│   ├── figures/                        # Empty
│   ├── metrics/                        # Empty
│   └── predictions/                    # Empty; prediction outputs are excluded
├── src/
│   ├── data/                           # Empty; future data utilities
│   ├── evaluation/                     # Empty; future evaluation code
│   ├── graphs/                         # Empty; future graph construction code
│   ├── models/                         # Empty; future model implementations
│   ├── training/                       # Empty; future training code
│   └── utils/                          # Empty; future shared utilities
└── tests/
    └── test_download_arctic_shift.py   # Offline synthetic downloader tests
```

This tree describes the **local working structure**, including empty directories intended for future development. Git does not track empty directories. Some locally present research materials may be ignored or untracked and therefore unavailable in a fresh clone. Sensitive or large local materials are excluded from Git as described in [Data Privacy and Reproducibility](#data-privacy-and-reproducibility). The experiment workflow is currently organized in Jupyter notebooks rather than a standalone application or package.

## Current Development Environment

The current development environment is **macOS ARM64 on Apple Silicon**:

- Python 3.12.16
- PyTorch 2.15.0
- PyTorch Geometric 2.8.1
- Transformers 5.26.0
- Apple Metal Performance Shaders (MPS)

Individual forward- and backward-propagation tests have passed for BERT, GraphSAGE, and GAT. On December 5, 2026, a one-step end-to-end synthetic compatibility test of trainable BERT + GraphSAGE and trainable BERT + GAT completed successfully on MPS. Both models passed forward, finite-loss, gradient-propagation, and parameter-update checks. This validates basic combined training compatibility, but it is **not** a classification performance benchmark; full-scale training remains untested. See the [research log](docs/RESEARCH_LOG.md) and [smoke-test notebook](notebooks/01_mps_end_to_end_smoke_test.ipynb) for details. Earlier Windows/CUDA environment configurations are preserved separately under `references/previous_environment/` and are not the current macOS setup.

## Environment Setup

The research workflow is primarily organized in notebooks, with the Arctic Shift collection utility and its offline tests in `scripts/` and `tests/`. The repository provides a Conda environment specification in `environment.yml`. It targets the current macOS ARM64 environment. Windows or Linux systems using NVIDIA CUDA may require platform-specific modifications, particularly to the PyTorch/CUDA dependencies. From the repository root:

```bash
conda env create -f environment.yml
conda activate cybershield-ald
python -m ipykernel install --user --name cybershield-ald --display-name "Python (CyberShield-ALD)"
```

Then select the **Python (CyberShield-ALD)** kernel in Jupyter. Environment recreation from this specification has **not yet been independently tested**.

## Evaluation Metrics

Planned model evaluation will report:

- Accuracy and macro F1
- Abusive-class precision, recall, and F1
- Confusion matrix
- Training runtime and memory consumption

## Research Roadmap

The following work remains planned or in progress:

1. Complete collection for the remaining subreddits.
2. Reconstruct the conversation graphs from the collected records.
3. Validate graph integrity and prevent train/development/test data leakage.
4. Review preliminary prediction diagnostics.
5. Validate full-scale combined BERT and GNN training on the current macOS environment.
6. Establish text-only baselines.
7. Conduct controlled GraphSAGE and GAT experiments.
8. Analyze and document results.

## Data Privacy and Reproducibility

Raw datasets, model checkpoints, predictions that may contain sensitive Reddit text, and archived experiments are excluded from Git version control. These materials can contain sensitive or identifying content, be large and costly to store, or require access and handling conditions that differ from source code. Do not commit raw comments, usernames, potentially sensitive predictions, credentials, or private data.

Reproducibility should be supported through documented methods, evaluation splits, environment specifications, and appropriately reviewed aggregate results. The public dataset and reference links above provide sources for the research materials; this repository does not claim that its full reconstructed dataset is available. Follow the relevant dataset terms and privacy requirements when collecting, processing, or sharing data.
