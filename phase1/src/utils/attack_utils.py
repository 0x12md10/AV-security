import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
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
        """Simpler PGD implementation that avoids gradient issues"""
        images = images.to(self.device)
        labels = labels.to(self.device)
        original_images = images.clone().detach()

        # Start with random noise
        adversarial_images = images + torch.randn_like(images) * epsilon
        adversarial_images = torch.clamp(adversarial_images, 0, 1)

        for i in range(iterations):
            # Create a new tensor that requires gradients
            adv_images_with_grad = adversarial_images.clone().detach().requires_grad_(True)
            
            # Forward pass
            outputs = self.model(adv_images_with_grad)
            loss = F.cross_entropy(outputs, labels)
            
            # Backward pass
            self.model.zero_grad()
            loss.backward()
            
            # Update adversarial images
            with torch.no_grad():
                gradient = adv_images_with_grad.grad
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

def create_attack_dataset(model, dataloader, attack_type='pgd', epsilon=0.3, save_dir='data/attacks'):
    """
    Create a dataset of adversarial examples for training the U-Net.
    """
    os.makedirs(save_dir, exist_ok=True)
    attack_generator = AttackGenerator(model)
    
    all_clean_images = []
    all_adv_images = []
    all_labels = []
    
    print(f"Generating {attack_type.upper()} attacks with epsilon={epsilon}...")
    
    for batch_idx, (images, labels) in enumerate(dataloader):
        if batch_idx % 50 == 0:
            print(f'Processing batch {batch_idx}/{len(dataloader)}')
        
        # Generate adversarial examples
        adv_images = attack_generator.generate_attack(images, labels, attack_type, epsilon)
        
        # Test attack success
        clean_acc, attack_success = attack_generator.test_attack_success(images, adv_images, labels)
        
        if batch_idx % 50 == 0:
            print(f'Batch {batch_idx}: Clean Acc: {clean_acc:.3f}, Attack Success: {attack_success:.3f}')
        
        # Store results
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
    }, save_path)
    
    print(f"Adversarial dataset saved to {save_path}")
    print(f"Dataset contains {len(clean_images)} samples")
    
    return clean_images, adv_images, labels