import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict

class PrunableLinear(nn.Module):
    """
    A custom linear layer that implements a HARD self-pruning mechanism using learnable gates
    and a Straight-Through Estimator (STE).
    
    This layer associates each weight with a learnable gate parameter. Soft gates are 
    binarized using a threshold, and gradients are routed through the binarization 
    step using the STE trick.
    """
    def __init__(self, in_features: int, out_features: int, threshold: float = 0.01):
        """
        Initializes the PrunableLinear layer.
        
        Args:
            in_features: Size of each input sample.
            out_features: Size of each output sample.
            threshold: Value below which soft gates are converted to 0 (hard pruning).
        """
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.threshold = threshold
        
        # Registering standard weight and bias as model parameters
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        
        # Registering gate_scores as a model parameter with the same shape as weight
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initializes weights using Kaiming uniform and gate scores using normal distribution."""
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        nn.init.zeros_(self.bias)
        # Initializing gate_scores to mean=2.0 (sigmoid(2) ≈ 0.88) keeps weights initially active
        # and prevents premature pruning/collapse during early training.
        nn.init.normal_(self.gate_scores, mean=2.0, std=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Performs the forward pass with hard-gated weights using STE.
        
        1. Compute soft gates: $g_{soft} = \sigma(s)$
        2. Compute hard gates: $g_{hard} = 1$ if $g_{soft} > 0.01$ else $0$
        3. Apply STE trick to bypass non-differentiable thresholding step.
        4. Apply hard gates to weights and perform linear transformation.
        """
        # 1. Compute soft gates
        soft_gates = torch.sigmoid(self.gate_scores)
        
        # 2. Binarize to create hard gates (0.0 or 1.0)
        hard_gates = (soft_gates > self.threshold).float()
        
        # 3. Straight-Through Estimator (STE) trick
        # During forward pass: gates act as hard_gates
        # During backward pass: gradients route through soft_gates
        gates = hard_gates.detach() - soft_gates.detach() + soft_gates
        
        # 4. Element-wise multiplication to calculate strictly pruned weights
        pruned_weights = self.weight * gates
        
        # Standard linear layer operation using pruned weights and bias
        return F.linear(x, pruned_weights, self.bias)

    def get_sparsity_loss(self) -> torch.Tensor:
        """
        Calculates the mean of the SOFT gates in this layer to encourage sparsity.
        Using mean normalizes the penalty across the layer, providing stable pruning behavior
        that does not scale disproportionately with the number of weights.
        """
        return torch.mean(torch.sigmoid(self.gate_scores))

    @torch.no_grad()
    def apply_pruning_mask(self) -> None:
        """
        Permanently zeros out weights where the soft gate is below the threshold.
        This solidifies the learned architecture.
        """
        soft_gates = torch.sigmoid(self.gate_scores)
        mask = (soft_gates > self.threshold).float()
        self.weight.data.mul_(mask)


class SelfPruningNet(nn.Module):
    """
    A feed-forward neural network for CIFAR-10 classification using HARD prunable layers.
    """
    def __init__(self, num_classes: int = 10):
        """
        Initializes the network with multiple PrunableLinear layers.
        
        Args:
            num_classes: Number of output classes (default 10 for CIFAR-10).
        """
        super(SelfPruningNet, self).__init__()
        self.flatten = nn.Flatten()
        
        # Architecture: Input (3072) -> Hidden1 (512) -> Hidden2 (256) -> Output (10)
        self.layer1 = PrunableLinear(32 * 32 * 3, 512)
        self.layer2 = PrunableLinear(512, 256)
        self.layer3 = PrunableLinear(256, num_classes)
        
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard forward pass through the sequence of prunable layers."""
        x = self.flatten(x)
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.layer3(x)
        return x

    def get_total_sparsity_loss(self) -> torch.Tensor:
        """
        Aggregates the L1 sparsity loss from all PrunableLinear layers in the network.
        """
        total_sparsity_loss = 0
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                total_sparsity_loss += module.get_sparsity_loss()
        return total_sparsity_loss

    def calculate_sparsity_level(self) -> float:
        """
        Reports the percentage of weights that have been effectively pruned using
        the hard threshold established in the PrunableLinear layers.
            
        Returns:
            The percentage of pruned weights in the network.
        """
        total_weights = 0
        pruned_weights = 0
        
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, PrunableLinear):
                    soft_gates = torch.sigmoid(module.gate_scores)
                    total_weights += soft_gates.numel()
                    # Use the layer's internal hard threshold requirement
                    pruned_weights += torch.sum(soft_gates <= module.threshold).item()
        
        return (pruned_weights / total_weights) * 100 if total_weights > 0 else 0.0

    def apply_global_pruning(self):
        """Triggers the permanent zeroing out of weights across all prunable layers."""
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                module.apply_pruning_mask()

    def get_gate_distribution(self) -> List[torch.Tensor]:
        """
        Maintains API compatibility with existing visualization code by returning 
        the soft gate distribution.
        """
        distributions = []
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, PrunableLinear):
                    distributions.append(torch.sigmoid(module.gate_scores).cpu())
        return distributions

    def get_all_gate_distributions(self) -> Dict[str, List[torch.Tensor]]:
        """
        Bonus: Returns both soft and hard gate distributions for deeper analysis.
        """
        soft_distributions = []
        hard_distributions = []
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, PrunableLinear):
                    soft_gates = torch.sigmoid(module.gate_scores).cpu()
                    hard_gates = (soft_gates > module.threshold).float().cpu()
                    
                    soft_distributions.append(soft_gates)
                    hard_distributions.append(hard_gates)
                    
        return {'soft': soft_distributions, 'hard': hard_distributions}