## NumPy vs PyTorch Comparison

Same 2-layer architecture, same hyperparameters, same dataset — only the implementation differs.

| Metric | NumPy (manual) | PyTorch (autograd) |
|---|---|---|
| Test accuracy | ~89% | ~88% |
| Epochs | 2800 | 2800 |
| Training time | 272.20 secs | 137.82 secs |
| Lines of code (model + training) | 150+ | ~80 |
| Backpropagation | Manual chain rule | `autograd` |

Both versions converge to the same accuracy, confirming the hand-derived backprop is mathematically equivalent to what autograd computes. PyTorch cuts the code roughly in half — mainly by removing the need to hand-derive and hand-code gradients for every layer, plus built-in `nn.Module` and optimizer classes replacing manual weight initialization and update loops. The ~1% gap is normal run to run training variance (weight initialization) rather than a difference between the two implementations; the gap persists at a similar size and direction fluctuates across reruns even with identical hyperparameters.
