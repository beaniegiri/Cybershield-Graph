# Research Log

This log records research milestones and their scope. Compatibility checks and preliminary pilots are not final performance evaluations.

## 2026-12-05 — Apple MPS end-to-end compatibility smoke test

**Notebook:** [`notebooks/01_mps_end_to_end_smoke_test.ipynb`](../notebooks/01_mps_end_to_end_smoke_test.ipynb)

### Purpose and setup

The experiment checked whether trainable BERT + GraphSAGE and trainable BERT + GAT can complete end-to-end computation on Apple Silicon using PyTorch MPS. It used the notebook's four synthetic conversation nodes and supervised only the target node for a single binary classification loss. Each architecture used its own trainable BERT encoder initialized from the same pretrained `bert-base-uncased` checkpoint. No real dataset was loaded.

For each model, the experiment performed a forward pass, checked that the loss was finite, propagated gradients through BERT, the GNN, and the classifier, and performed one AdamW optimizer step. Each component's parameter update was verified. Both models completed these checks on MPS.

### Results

| Model | Forward | Finite loss | BERT, GNN, classifier gradients | BERT, GNN, classifier parameter updates | Device | Reported runtime | Current allocated memory | Driver allocated memory |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| BERT + GraphSAGE | Pass | Pass | Pass | Pass | Apple MPS | 4.60 s | 1672.69 MiB | 2084.09 MiB |
| BERT + GAT | Pass | Pass | Pass | Pass | Apple MPS | 0.47 s | 1670.01 MiB | 2084.11 MiB |

The reported memory values are allocation snapshots, **not peak-memory measurements**. The runtimes come from sequential execution; model initialization, GPU initialization, execution order, and other overhead may affect them. They must not be interpreted as evidence that GAT is faster than GraphSAGE.

### Interpretation and limitations

This was a **single-step synthetic computational compatibility experiment**, not a classification performance benchmark. It provides no evidence about accuracy, macro F1, abusive-class recall, generalization, training stability over multiple steps, or relative model performance. It did not use the project datasets or evaluate the test split, and it is not an exact reproduction of the ACL paper.

The successful run confirms that the tested forward and backward paths and one optimizer update completed on MPS for both architectures in this environment. Full-scale training remains untested. Recreation of the Conda environment from `environment.yml` also remains untested.
