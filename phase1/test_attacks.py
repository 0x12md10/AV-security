import torch
from torch.utils.data import DataLoader
import sys
from pathlib import Path

# Add the current directory to Python path
sys.path.append(str(Path(__file__).parent))

from src.utils.attack_utils import AttackGenerator
from src.models.classifier import TrafficSignCNN
from src.utils.data_loader import GTSRB_Dataset, data_transforms

def main():
    # Load your trained model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = TrafficSignCNN(num_classes=43)
    model.load_state_dict(torch.load('../saved_models/classifier_base.pth', map_location=device, weights_only=True))
    
    # Test with a small batch
    dataset = GTSRB_Dataset(root_dir='../data/GTSRB/Training', transform=data_transforms['test'])
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)
    images, labels = next(iter(dataloader))
    
    print(f"Testing with batch of {images.shape[0]} images")
    print(f"Labels: {labels.tolist()}")
    
    # Test attacks
    attack_generator = AttackGenerator(model, device=device)
    
    # Test FGSM
    print("\n" + "="*50)
    print("Testing FGSM Attack...")
    adv_images_fgsm = attack_generator.generate_attack(images, labels, 'fgsm', 0.3)
    clean_acc, attack_success = attack_generator.test_attack_success(images, adv_images_fgsm, labels)
    print(f"FGSM - Clean accuracy: {clean_acc:.3f}, Attack success rate: {attack_success:.3f}")
    
    # Test PGD
    print("\n" + "="*50)
    print("Testing PGD Attack...")
    adv_images_pgd = attack_generator.generate_attack(images, labels, 'pgd', 0.3)
    clean_acc, attack_success = attack_generator.test_attack_success(images, adv_images_pgd, labels)
    print(f"PGD - Clean accuracy: {clean_acc:.3f}, Attack success rate: {attack_success:.3f}")
    
    # Show some examples
    with torch.no_grad():
        clean_preds = model(images.to(device)).argmax(dim=1)
        fgsm_preds = model(adv_images_fgsm).argmax(dim=1)
        pgd_preds = model(adv_images_pgd).argmax(dim=1)
        
        print(f"\nExample predictions:")
        for i in range(3):
            print(f"Image {i}: True={labels[i]}, Clean={clean_preds[i]}, FGSM={fgsm_preds[i]}, PGD={pgd_preds[i]}")

if __name__ == "__main__":
    main()