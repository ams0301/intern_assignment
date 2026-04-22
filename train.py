import logging
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Tuple

# Configure module-level logger
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

class EarlyStopping:
    """
    Optional early stopping logic based on validation accuracy to halt 
    training when improvements plateau.
    
    Usage in main loop:
        early_stopper = EarlyStopping(patience=5)
        ...
        early_stopper(val_acc)
        if early_stopper.early_stop:
            break
    """
    def __init__(self, patience: int = 5, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_acc = None
        self.early_stop = False

    def __call__(self, val_acc: float):
        if self.best_acc is None:
            self.best_acc = val_acc
        elif val_acc < self.best_acc + self.min_delta:
            self.counter += 1
            logger.info(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_acc = val_acc
            self.counter = 0


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    lambda_sparsity: float,
    epoch: int
) -> float:
    """
    Executes one full training epoch over the dataset.
    
    This custom training loop implements lambda scheduling, gradient clipping, 
    and enhanced monitoring of pruning dynamics.
    """
    model.train()
    running_loss = 0.0
    
    # 1. Lambda Scheduling
    # Gradually increase lambda to prevent premature pruning that hurts learning.
    # Since total_epochs is not in the signature, we use a 15-epoch linear warmup.
    warmup_epochs = 15.0
    effective_lambda = lambda_sparsity * min(1.0, epoch / warmup_epochs)
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]", leave=False)
    
    for inputs, targets in pbar:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        
        # Forward Pass
        outputs = model(inputs)
        
        # Loss Computation
        classification_loss = criterion(outputs, targets)
        sparsity_loss = model.get_total_sparsity_loss()
        
        # Total Loss with Scheduled Lambda
        total_loss = classification_loss + (effective_lambda * sparsity_loss)
        total_loss.backward()
        
        # 2. Gradient Clipping
        # Prevents exploding gradients, ensuring stable pruning updates.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # Optimizer Step
        optimizer.step()
        
        # 3. Compute Additional Metrics for Logging
        # Safe extraction of average gate value across all custom prunable layers
        total_gate_sum = 0.0
        total_gate_count = 0
        with torch.no_grad():
            for module in model.modules():
                # Check for the custom gate attribute without breaking typing
                if hasattr(module, 'gate_scores'):
                    soft_gates = torch.sigmoid(module.gate_scores)
                    total_gate_sum += soft_gates.sum().item()
                    total_gate_count += soft_gates.numel()
                    
        avg_gate_val = (total_gate_sum / total_gate_count) if total_gate_count > 0 else 0.0
        current_sparsity = model.calculate_sparsity_level()
        
        # Track and log structured metrics
        running_loss += total_loss.item()
        pbar.set_postfix({
            'Total Loss': f"{total_loss.item():.3f}",
            'Cls Loss': f"{classification_loss.item():.3f}",
            'Sp Loss': f"{sparsity_loss.item():.1f}",
            'eff_λ': f"{effective_lambda:.1e}",
            'Sp %': f"{current_sparsity:.1f}%",
            'Avg Gate': f"{avg_gate_val:.3f}"
        })
        
    avg_train_loss = running_loss / len(dataloader)
    return avg_train_loss


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int
) -> Tuple[float, float, float]:
    """
    Evaluates the model on the validation/test set.
    """
    model.eval()
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Valid]", leave=False)
    
    for inputs, targets in pbar:
        inputs, targets = inputs.to(device), targets.to(device)
        
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        running_loss += loss.item()
        
        _, predicted = torch.max(outputs.data, 1)
        total_samples += targets.size(0)
        correct_predictions += (predicted == targets).sum().item()
        
    avg_val_loss = running_loss / len(dataloader)
    val_accuracy = (correct_predictions / total_samples) * 100.0
    current_sparsity = model.calculate_sparsity_level()
    
    logger.info(
        f"Epoch {epoch} Results - "
        f"Val Loss: {avg_val_loss:.4f} | "
        f"Val Acc: {val_accuracy:.2f}% | "
        f"Sparsity Level: {current_sparsity:.2f}%"
    )
    
    return avg_val_loss, val_accuracy, current_sparsity