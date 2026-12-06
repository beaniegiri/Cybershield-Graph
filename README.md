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
├── docs/                                # Empty; future project documentation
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
├── notebooks/                          # Empty; future top-level notebooks
├── references/
│   └── previous_environment/           # Preserved earlier Windows/CUDA setup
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
└── tests/                              # Empty; future tests
```

This tree describes the **local working structure**, including empty directories intended for future development. Git does not track empty directories. At the time this README was updated, the tracked project files were `.gitignore`, `README.md`, `environment.yml`, and `requirements.txt`; the local `data/` and `experiments/` contents are ignored, and `references/` is present locally but untracked. The files shown inside those directories may therefore not be available in a fresh clone. Sensitive or large local materials are excluded from Git as described in [Data Privacy and Reproducibility](#data-privacy-and-reproducibility). The experiment workflow is currently organized in Jupyter notebooks rather than a standalone application or package.

## Current Development Environment

The current development environment is **macOS ARM64 on Apple Silicon**:

- Python 3.12.16
- PyTorch 2.15.0
- PyTorch Geometric 2.8.1
- Transformers 5.26.0
- Apple Metal Performance Shaders (MPS)

Individual forward- and backward-propagation tests have passed for BERT, GraphSAGE, and GAT. Combined end-to-end BERT and GNN training on macOS has **not** yet been validated. Earlier Windows/CUDA environment configurations are preserved separately under `references/previous_environment/` and are not the current macOS setup.

## Environment Setup

The repository provides a Conda environment specification in `environment.yml`. It targets the current macOS ARM64 environment. Windows or Linux systems using NVIDIA CUDA may require platform-specific modifications, particularly to the PyTorch/CUDA dependencies. From the repository root:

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
5. Validate combined BERT and GNN training on the current macOS environment.
6. Establish text-only baselines.
7. Conduct controlled GraphSAGE and GAT experiments.
8. Analyze and document results.

## Data Privacy and Reproducibility

Raw datasets, model checkpoints, predictions that may contain sensitive Reddit text, and archived experiments are excluded from Git version control. These materials can contain sensitive or identifying content, be large and costly to store, or require access and handling conditions that differ from source code. Do not commit raw comments, usernames, potentially sensitive predictions, credentials, or private data.

Reproducibility should be supported through documented methods, evaluation splits, environment specifications, and appropriately reviewed aggregate results. The public dataset and reference links above provide sources for the research materials; this repository does not claim that its full reconstructed dataset is available. Follow the relevant dataset terms and privacy requirements when collecting, processing, or sharing data.
