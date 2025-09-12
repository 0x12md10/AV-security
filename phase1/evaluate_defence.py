# evaluate_defense.py
import torch
from torch.utils.data import DataLoader
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from src.models.unet import UNetDenoiser
from src.models.classifier import TrafficSignCNN
from src.utils.data_loader import GTSRB_Dataset, data_transforms
from src.utils.attack_utils import AttackGenerator

def test_defense():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load models
    classifier = TrafficSignCNN(num_classes=43).to(device)
    classifier.load_state_dict(torch.load('../saved_models/classifier_base.pth', map_location=device, weights_only=True))
    classifier.eval()
    
    unet = UNetDenoiser().to(device)
    unet.load_state_dict(torch.load('../saved_models/unet_denoiser.pth', map_location=device, weights_only=True))
    unet.eval()
    
    # Test data
    dataset = GTSRB_Dataset(root_dir='../data/GTSRB/Training', transform=data_transforms['test'])
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
    images, labels = next(iter(dataloader))
    
    # Generate attacks
    attack_generator = AttackGenerator(classifier, device=device)
    adv_images = attack_generator.generate_attack(images, labels, 'pgd', 0.3)
    
    # Test different defense scenarios
    with torch.no_grad():
        # 1. Clean images (baseline)
        clean_preds = classifier(images.to(device)).argmax(dim=1)
        clean_acc = (clean_preds == labels.to(device)).float().mean()
        
        # 2. Adversarial images without defense
        adv_preds = classifier(adv_images).argmax(dim=1)
        attack_success = (adv_preds != labels.to(device)).float().mean()
        
        # 3. Adversarial images with U-Net defense
        cleaned_images = unet(adv_images)
        defended_preds = classifier(cleaned_images).argmax(dim=1)
        defense_acc = (defended_preds == labels.to(device)).float().mean()
    
    print("=== DEFENSE SYSTEM EVALUATION ===")
    print(f"Clean accuracy: {clean_acc.item():.3f}")
    print(f"Attack success rate: {attack_success.item():.3f}")
    print(f"Defense accuracy: {defense_acc.item():.3f}")
    print(f"Defense improvement: {defense_acc.item() - attack_success.item():.3f}")
    
    # Show some examples
    print("\nExample predictions:")
    for i in range(3):
        print(f"Image {i}: True={labels[i]}, Clean={clean_preds[i]}, Adv={adv_preds[i]}, Defended={defended_preds[i]}")

if __name__ == "__main__":
    test_defense()