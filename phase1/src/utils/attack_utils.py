import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os
import foolbox as fb

class FoolboxAttackGenerator:
    """
    Simplified attack generator using Foolbox.
    """
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()
        
        # Create Foolbox model
        self.fmodel = fb.PyTorchModel(self.model, bounds=(0, 1), device=device)
    
    def generate_attack(self, images, labels, attack_type='pgd', epsilon=0.3):
        """
        Generate adversarial examples using Foolbox.
        """
        # Move inputs to device
        images, labels = images.to(self.device), labels.to(self.device)
        
        # Convert to numpy for Foolbox
        images_np = images.cpu().numpy()
        labels_np = labels.cpu().numpy()
        
        # Choose attack
        if attack_type.lower() == 'fgsm':
            attack = fb.attacks.LinfFastGradientAttack()
        elif attack_type.lower() == 'pgd':
            attack = fb.attacks.LinfPGD(steps=10, random_start=True)
        elif attack_type.lower() == 'bim':
            attack = fb.attacks.LinfBasicIterativeAttack(steps=10)
        elif attack_type.lower() == 'deepfool':
            attack = fb.attacks.LinfDeepFoolAttack(steps=50)
        else:
            raise ValueError(f"Unknown attack type: {attack_type}")
        
        try:
            # Generate attack - Foolbox returns numpy arrays
            adversarials_np = attack(self.fmodel, images_np, labels_np, epsilons=epsilon)
            
            # Convert back to torch tensor and move to device
            if isinstance(adversarials_np, tuple):
                adversarials_np = adversarials_np[0]  # Handle tuple return
                
            adversarials_torch = torch.from_numpy(adversarials_np).float().to(self.device)
            return adversarials_torch
            
        except Exception as e:
            print(f"Error generating {attack_type} attack: {e}")
            # Return original images if attack fails
            return images
    
    def test_attack_success(self, clean_images, adversarial_images, labels):
        """
        Test the success rate of the attack.
        """
        # Ensure all tensors are on the same device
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
    attack_generator = FoolboxAttackGenerator(model)
    
    all_clean_images = []
    all_adv_images = []
    all_labels = []
    
    for batch_idx, (images, labels) in enumerate(dataloader):
        if batch_idx % 50 == 0:
            print(f'Processing batch {batch_idx}/{len(dataloader)}')
        
        # Generate adversarial examples
        adv_images = attack_generator.generate_attack(images, labels, attack_type, epsilon)
        
        # Test attack success
        clean_acc, attack_success = attack_generator.test_attack_success(
            images.to(attack_generator.device), 
            adv_images, 
            labels.to(attack_generator.device)
        )
        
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
    torch.save({
        'clean_images': clean_images,
        'adversarial_images': adv_images,
        'labels': labels,
        'attack_type': attack_type,
        'epsilon': epsilon
    }, os.path.join(save_dir, f'adversarial_dataset_{attack_type}_{epsilon}.pt'))
    
    print(f"Adversarial dataset saved with {len(clean_images)} samples")
    return clean_images, adv_images, labels

# Test function for Foolbox
if __name__ == "__main__":
    import sys
    from pathlib import Path
    
    # Add the phase1 directory to Python path
    phase1_root = Path(__file__).parent.parent.parent  # Goes from src/utils/ to phase1/
    sys.path.append(str(phase1_root))
    
    try:
        # Now try to import
        from src.models.classifier import TrafficSignCNN
        from src.utils.data_loader import GTSRB_Dataset, data_transforms
        
        # Load your trained model
        model = TrafficSignCNN(num_classes=43)
        model.load_state_dict(torch.load('saved_models/classifier_base.pth', map_location='cpu', weights_only=True))
        
        # Test with a small batch
        dataset = GTSRB_Dataset(root_dir='data/gtsrb/Training', transform=data_transforms['test'])
        dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
        
        # Test all 4 attack types
        attack_generator = FoolboxAttackGenerator(model)
        images, labels = next(iter(dataloader))
        
        attacks_to_test = ['fgsm', 'pgd', 'bim', 'deepfool']
        
        for attack_name in attacks_to_test:
            print(f"\nTesting {attack_name.upper()} attack...")
            try:
                adv_images = attack_generator.generate_attack(images, labels, attack_name, 0.3)
                clean_acc, attack_success = attack_generator.test_attack_success(
                    images.to(attack_generator.device), 
                    adv_images, 
                    labels.to(attack_generator.device)
                )
                print(f"{attack_name.upper()} - Clean acc: {clean_acc:.3f}, Attack success: {attack_success:.3f}")
            except Exception as e:
                print(f"Error with {attack_name}: {e}")
                
    except ImportError as e:
        print(f"Import error: {e}")
        print("Please run this script from the phase1 directory or adjust the paths.")