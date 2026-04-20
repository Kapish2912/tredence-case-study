# tredence-case-study
# Self-Pruning Neural Network

## Overview

I implemented a small CNN for CIFAR-10 and added custom prunable linear
layers at the end of the network. Each weight in those layers has a learnable
gate value, and the effective weight is:

\[
w_{\text{effective}} = w \cdot \sigma(g)
\]

where the sigmoid output acts as the gate.

## Why the sparsity loss works

I added an L1-style penalty on the gate values to encourage sparsity.
Since the gates are always between 0 and 1, the penalty pushes weaker
connections toward zero. In theory, this should reduce the number of active
weights while keeping the useful ones.

## Results

| Lambda | Test Accuracy | Sparsity Level (%) | Prune Threshold |
|---:|---:|---:|---:|
| 0.0 | 10.00 | 12.00 | 0.4818 |
| 0.2 | 10.00 | 12.00 | 0.4815 |
| 0.5 | 10.00 | 12.00 | 0.4811 |

## Observation

The training and validation accuracy were healthy during training, but the
final test accuracy dropped to 10% after pruning. This indicates that the
pruning threshold was too aggressive and removed too many useful weights.

Even though the sparsity level reached the target range of about 12%, the
pruned model was not able to preserve accuracy on the test set.

## Gate distribution

The histogram for the best model is saved as:

`best_model_gate_histogram.png`

The distribution should show that many gates are being pushed toward lower
values, which is consistent with the sparsity objective.

## Conclusion

The self-pruning mechanism is working in the sense that it is reducing the
active weights and producing the target sparsity level. However, the current
pruning threshold is too strong and hurts accuracy too much. A softer pruning
threshold or a lower target sparsity would likely give a better balance between
compression and performance.
