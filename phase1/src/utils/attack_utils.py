import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os

class AttackGenerator:
    """
    Adversarial attack generator using pure PyTorch.
    """
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()  # Set to evaluation mode
    
    def fgsm_attack(self, images, labels, epsilon=0.3):
        """Fast Gradient Sign Method (FGSM)"""
        images = images.to(self.device)
        labels = labels.to(self.device)
        images.requires_grad = True
        
        # Forward pass
        outputs = self.model(images)
        loss = F.cross_entropy(outputs, labels)
        
        # Backward pass to get gradients
        self.model.zero_grad()
        loss.backward()
        
        # Create adversarial examples
        gradient = images.grad.data
        adversarial_images = images + epsilon * gradient.sign()
        adversarial_images = torch.clamp(adversarial_images, 0, 1)  # Keep valid pixel range
        
        return adversarial_images.detach()
    
    def pgd_attack(self, images, labels, epsilon=0.3, alpha=0.01, iterations=10):
        """Projected Gradient Descent (PGD) - stronger attack"""
        images = images.to(self.device)
        labels = labels.to(self.device)
        original_images = images.clone().detach()
        
        # Start with random noise within epsilon bound
        noise = torch.randn_like(images) * epsilon
        adversarial_images = torch.clamp(images + noise, 0, 1)
        adversarial_images.requires_grad = True
        
        for i in range(iterations):
            # Forward pass
            outputs = self.model(adversarial_images)
            loss = F.cross_entropy(outputs, labels)
            
            # Backward pass
            self.model.zero_grad()
            loss.backward()
            
            # Update adversarial images
            with torch.no_grad():
                gradient = adversarial_images.grad
                adversarial_images = adversarial_images + alpha * gradient.sign()
                
                # Project back to epsilon ball around original images
                delta = torch.clamp(adversarial_images - original_images, min=-epsilon, max=epsilon)
                adversarial_images = torch.clamp(original_images + delta, 0, 1)
            
            adversarial_images.requires_grad = True
        
        return adversarial_images.detach()
    
    def bim_attack(self, images, labels, epsilon=0.3, alpha=0.01, iterations=10):
        """Basic Iterative Method (BIM) attack"""
        images = images.to(self.device)
        labels = labels.to(self.device)
        original_images = images.clone().detach()
        
        # Start from original images
        adversarial_images = images.clone().detach()
        
        for i in range(iterations):
            adversarial_images.requires_grad = True
            
            # Forward pass
            outputs = self.model(adversarial_images)
            loss = F.cross_entropy(outputs, labels)
            
            # Backward pass
            self.model.zero_grad()
            loss.backward()
            
            # Update adversarial images
            with torch.no_grad():
                gradient = adversarial_images.grad
                adversarial_images = adversarial_images + alpha * gradient.sign()
                
                # Project back to epsilon ball
                delta = torch.clamp(adversarial_images - original_images, min=-epsilon, max=epsilon)
                adversarial_images = torch.clamp(original_images + delta, 0, 1)
        
        return adversarial_images.detach()
    
    def generate_attack(self, images, labels, attack_type='pgd', epsilon=0.3):
        """Generate adversarial examples for a batch"""
        if attack_type.lower() == 'fgsm':
            return self.fgsm_attack(images, labels, epsilon)
        elif attack_type.lower() == 'pgd':
            return self.pgd_attack(images, labels, epsilon)
        elif attack_type.lower() == 'bim':
            return self.bim_attack(images, labels, epsilon)
        else:
            raise ValueError(f"Unknown attack type: {attack_type}")
    
    def test_attack_success(self, clean_images, adversarial_images, labels):
        """Test the success rate of the attack"""
        clean_images = clean_images.to(self.device)
        adversarial_images = adversarial_images.to(self.device)
        labels = labels.to(self.device)
        
        with torch.no_grad():
            # Predict on clean images
            clean_outputs = self.model(clean_images)
            clean_preds = clean_outputs.argmax(dim=1)
            clean_accuracy = (clean_preds == labels).float().mean()
            
            # Predict on adversarial images
            adv_outputs = self.model(adversarial_images)
            adv_preds = adv_outputs.argmax(dim=1)
            attack_success_rate = (adv_preds != labels).float().mean()
            
        return clean_accuracy.item(), attack_success_rate.item()

# This function should be OUTSIDE the AttackGenerator class
def create_attack_dataset(model, dataloader, attack_type='pgd', epsilon=0.3, save_dir='data/attacks'):
    """
    Create a dataset of adversarial examples for training the U-Net.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Set device and move model to it
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    attack_generator = AttackGenerator(model, device=device)
    
    all_clean_images = []
    all_adv_images = []
    all_labels = []
    
    print(f"Generating {attack_type.upper()} attacks with epsilon={epsilon}...")
    print(f"Using device: {device}")
    
    for batch_idx, (images, labels) in enumerate(dataloader):
        if batch_idx % 50 == 0:
            print(f'Processing batch {batch_idx}/{len(dataloader)}')
        
        # Move data to device
        images = images.to(device)
        labels = labels.to(device)
        
        # Generate adversarial examples
        adv_images = attack_generator.generate_attack(images, labels, attack_type, epsilon)
        
        # Test attack success
        clean_acc, attack_success = attack_generator.test_attack_success(images, adv_images, labels)
        
        if batch_idx % 50 == 0:
            print(f'Batch {batch_idx}: Clean Acc: {clean_acc:.3f}, Attack Success: {attack_success:.3f}')
        
        # Store results (move back to CPU for storage)
        all_clean_images.append(images.cpu())
        all_adv_images.append(adv_images.cpu())
        all_labels.append(labels.cpu())
    
    # Concatenate all batches
    clean_images = torch.cat(all_clean_images)
    adv_images = torch.cat(all_adv_images)
    labels = torch.cat(all_labels)
    
    # Save the adversarial dataset
    save_path = os.path.join(save_dir, f'adversarial_dataset_{attack_type}_{epsilon}.pt')
    torch.save({
        'clean_images': clean_images,
        'adversarial_images': adv_images,
        'labels': labels,
        'attack_type': attack_type,
        'epsilon': epsilon
    }, save_path)  # ← Remove this parameter
    
    print(f"Adversarial dataset saved to {save_path}")
    print(f"Dataset contains {len(clean_images)} samples")
    
    return clean_images, adv_images, labels

# Test function
if __name__ == "__main__":
    # Test the attacks work
    import sys
    from pathlib import Path
    
    phase1_root = Path(__file__).parent.parent.parent
    sys.path.append(str(phase1_root))
    
    try:
        from src.models.classifier import TrafficSignCNN
        from src.utils.data_loader import GTSRB_Dataset, data_transforms
        
        # Load model
        model = TrafficSignCNN(num_classes=43)
        model.load_state_dict(torch.load('../../saved_models/classifier_base.pth', map_location='cpu', weights_only=True))
        
        # Test attacks
        dataset = GTSRB_Dataset(root_dir='../../data/GTSRB/Training', transform=data_transforms['test'])
        dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
        images, labels = next(iter(dataloader))
        
        attack_generator = AttackGenerator(model)
        
        for attack_name in ['fgsm', 'pgd', 'bim']:
            print(f"\nTesting {attack_name.upper()}...")
            adv_images = attack_generator.generate_attack(images, labels, attack_name, 0.3)
            clean_acc, attack_success = attack_generator.test_attack_success(images, adv_images, labels)
            print(f"{attack_name.upper()} - Clean: {clean_acc:.3f}, Attack Success: {attack_success:.3f}")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

def add_weight_randomization(model, noise_std=0.01, verbose=True):
    """
    Add small Gaussian noise to model parameters to obfuscate gradients.
    This defends against white-box attacks by making gradients unreliable.
    
    Args:
        model: PyTorch model to randomize
        noise_std: Standard deviation of the Gaussian noise
        verbose: Whether to print statistics
    """
    original_params = []
    randomized_params = []
    
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.requires_grad:
                # Store original values for statistics
                original_params.append(param.data.clone())
                
                # Add Gaussian noise
                noise = torch.randn_like(param) * noise_std
                param.add_(noise)
                
                randomized_params.append(param.data.clone())
    
    if verbose:
        # Calculate statistics
        orig_tensor = torch.cat([p.flatten() for p in original_params])
        rand_tensor = torch.cat([p.flatten() for p in randomized_params])
        
        print(f"Weight Randomization Applied (σ={noise_std}):")
        print(f"  Original mean: {orig_tensor.mean().item():.6f}")
        print(f"  Randomized mean: {rand_tensor.mean().item():.6f}")
        print(f"  Original std: {orig_tensor.std().item():.6f}")
        print(f"  Randomized std: {rand_tensor.std().item():.6f}")
        print(f"  Max change: {(rand_tensor - orig_tensor).abs().max().item():.6f}")