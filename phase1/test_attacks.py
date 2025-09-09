# test_attacks.py in phase1 directory
import torch
from torch.utils.data import DataLoader
import sys
from pathlib import Path

# Add the current directory to Python path
sys.path.append(str(Path(__file__).parent))

from src.utils.attack_utils import FoolboxAttackGenerator
from src.models.classifier import TrafficSignCNN
from src.utils.data_loader import GTSRB_Dataset, data_transforms

def main():
    # Load your trained model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = TrafficSignCNN(num_classes=43)
    model.load_state_dict(torch.load('saved_models/classifier_base.pth', map_location=device, weights_only=True))
    
    # Test with a small batch
    dataset = GTSRB_Dataset(root_dir='data/gtsrb/Training', transform=data_transforms['test'])
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    # Test all 4 attack types
    attack_generator = FoolboxAttackGenerator(model, device=device)
    images, labels = next(iter(dataloader))
    
    attacks_to_test = ['fgsm', 'pgd', 'bim', 'deepfool']
    
    for attack_name in attacks_to_test:
        print(f"\nTesting {attack_name.upper()} attack...")
        try:
            adv_images = attack_generator.generate_attack(images, labels, attack_name, 0.3)
            clean_acc, attack_success = attack_generator.test_attack_success(
                images.to(device), 
                adv_images, 
                labels.to(device)
            )
            print(f"{attack_name.upper()} - Clean acc: {clean_acc:.3f}, Attack success: {attack_success:.3f}")
            
        except Exception as e:
            print(f"Error with {attack_name}: {e}")

if __name__ == "__main__":
    main()