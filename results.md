# Self-Pruning Neural Network: Experimental Analysis

This report analyzes the trade-off between the $L_1$ Sparsity penalty (Lambda), resulting network sparsity, and final test accuracy on CIFAR-10.

## 1. Quantitative Results

| Lambda | Test Accuracy (%) | Sparsity Level (%) | Avg Gate Value |
|--------|-------------------|--------------------|----------------|
| 1e-04 | 49.03 | 99.28 | 0.0107 |
| 1e-03 | 33.13 | 99.98 | 0.0059 |
| 1e-02 | 10.00 | 100.00 | 0.0056 |

## 2. Best Model Selection

**Optimal Lambda:** 1e-04
- **Accuracy:** 49.03%
- **Sparsity:** 99.28%
- **Combined Score:** 68.89 (Calculated as Accuracy + Alpha * Sparsity)

### Post-Training Hard Pruning Results
- **Accuracy after applying hard pruning mask:** 49.03%
- **Accuracy variation:** -0.00%

## 3. Key Engineering Insights

- **Effect of Lambda on Sparsity:** As lambda increases, the $L_1$ penalty exerts higher pressure, driving a larger percentage of gate scores below the threshold. This is mathematically visible in the overlaid histogram, where higher lambdas show a larger spike at 0.
- **Effect on Accuracy:** Increased sparsity naturally reduces model capacity. The data demonstrates the expected inverse relationship between sparsity level and classification accuracy.
- **Bimodal Clustering:** The Straight-Through Estimator (STE) and $L_1$ regularization successfully force the network weights into a bimodal distribution (clusters near 0 and 1), confirming that the network is performing true feature selection rather than mere weight decay.
