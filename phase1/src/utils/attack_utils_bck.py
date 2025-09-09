import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from adversarial_robustness_toolbox import attacks
from adversarial_robustness_toolbox.attacks.evasion import FastGradientMethod, ProjectedGradientDescent, BasicIterativeMethod, DeepFool
import numpy as np
import os
from pathlib import Path

class AttackGenerator:
    """
    Utility class to generate adversarial attacks using ART library.
    """
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval()  # Set to evaluation mode
        
    def generate_attack(self, images, labels, attack_type='pgd', epsilon=0.3):
        """
        Generate adversarial examples for a batch of images.
        
        Args:
            images: Clean input images (torch Tensor)
            labels: True labels (torch Tensor)
            attack_type: Type of attack ('fgsm', 'pgd', 'bim', 'deepfool')
            epsilon: Attack strength
            
        Returns:
            adversarial_images: Generated adversarial examples
        """
        # Move data to CPU for ART (ART works with numpy arrays on CPU)
        images_np = images.cpu().numpy()
        labels_np = labels.cpu().numpy()
        
        # Create ART classifier wrapper
        from art.estimators.classification import PyTorchClassifier
        art_classifier = PyTorchClassifier(
            model=self.model,
            loss=nn.CrossEntropyLoss(),
            input_shape=(3, 64, 64),
            nb_classes=43,
            device_type='gpu' if torch.cuda.is_available() else 'cpu'
        )
        
        # Generate attacks based on type
        if attack_type.lower() == 'fgsm':
            attack = FastGradientMethod(estimator=art_classifier, eps=epsilon)
        elif attack_type.lower() == 'pgd':
            attack = ProjectedGradientDescent(estimator=art_classifier, eps=epsilon, max_iter=10)
        elif attack_type.lower() == 'bim':
            attack = BasicIterativeMethod(estimator=art_classifier, eps=epsilon, max_iter=10)
        elif attack_type.lower() == 'deepfool':
            attack = DeepFool(classifier=art_classifier)
        else:
            raise ValueError(f"Unknown attack type: {attack_type}")
        
        # Generate adversarial examples
        adversarial_images_np = attack.generate(x=images_np, y=labels_np)
        
        # Convert back to torch tensor and move to device
        adversarial_images = torch.from_numpy(adversarial_images_np).to(self.device)
        
        return adversarial_images
    
    def test_attack_success(self, clean_images, adversarial_images, labels):
        """
        Test the success rate of the attack.
        """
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
    
    for batch_idx, (images, labels) in enumerate(dataloader):
        images, labels = images.to(attack_generator.device), labels.to(attack_generator.device)
        
        # Generate adversarial examples
        adv_images = attack_generator.generate_attack(images, labels, attack_type, epsilon)
        
        # Test attack success
        clean_acc, attack_success = attack_generator.test_attack_success(images, adv_images, labels)
        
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

# Test function
if __name__ == "__main__":
    # Load your trained model
    from src.models.classifier import TrafficSignCNN
    model = TrafficSignCNN(num_classes=43)
    model.load_state_dict(torch.load('saved_models/classifier_base.pth', map_location='cpu'))
    
    # Test with a small batch
    from src.utils.data_loader import GTSRB_Dataset, data_transforms
    dataset = GTSRB_Dataset(root_dir='data/gtsrb/Training', transform=data_transforms['test'])
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    # Test attack generation
    attack_generator = AttackGenerator(model)
    images, labels = next(iter(dataloader))
    adv_images = attack_generator.generate_attack(images, labels, 'fgsm', 0.3)
    
    clean_acc, attack_success = attack_generator.test_attack_success(images, adv_images, labels)
    print(f"Clean accuracy: {clean_acc:.3f}")
    print(f"Attack success rate: {attack_success:.3f}")