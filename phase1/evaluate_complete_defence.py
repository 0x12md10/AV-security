import torch
from torch.utils.data import DataLoader
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from src.models.unet import UNetDenoiser
from src.models.classifier import TrafficSignCNN
from src.utils.data_loader import GTSRB_Dataset, data_transforms
from src.utils.attack_utils import AttackGenerator, add_weight_randomization

def evaluate_complete_defense():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load models
    classifier = TrafficSignCNN(num_classes=43).to(device)
    classifier.load_state_dict(torch.load('../saved_models/classifier_base.pth', map_location=device, weights_only=True))
    classifier.eval()
    
    unet = UNetDenoiser().to(device)
    unet.load_state_dict(torch.load('../saved_models/unet_universal.pth', map_location=device, weights_only=True))
    unet.eval()
    
    # Test data
    dataset = GTSRB_Dataset(root_dir='../data/GTSRB/Training', transform=data_transforms['test'])
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    attack_generator = AttackGenerator(classifier, device=device)
    attack_types = ['pgd', 'fgsm', 'bim']
    
    print("=== COMPLETE DEFENSE EVALUATION (with Weight Randomization) ===")
    print(f"{'Attack':<6} | {'Clean':<6} | {'Attack':<6} | {'Defense':<6} | {'Defense+WR':<6} | {'Improvement':<10}")
    print("-" * 80)
    
    results = {}
    
    for attack_type in attack_types:
        clean_accs, attack_successes, defense_accs, defense_wr_accs = [], [], [], []
        
        for i, (images, labels) in enumerate(dataloader):
            if i >= 10:  # Test on 10 batches for better statistics
                break
                
            # Generate attacks
            adv_images = attack_generator.generate_attack(images, labels, attack_type, 0.3)
            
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
                
                # 4. Adversarial images with U-Net defense + Weight Randomization
                add_weight_randomization(classifier, noise_std=0.005, verbose=True)
                defended_wr_preds = classifier(cleaned_images).argmax(dim=1)
                defense_wr_acc = (defended_wr_preds == labels.to(device)).float().mean()
                # Reset classifier for next batch
                classifier.load_state_dict(torch.load('../saved_models/classifier_base.pth', map_location=device, weights_only=True))
                classifier.eval()
            
            clean_accs.append(clean_acc.item())
            attack_successes.append(attack_success.item())
            defense_accs.append(defense_acc.item())
            defense_wr_accs.append(defense_wr_acc.item())
        
        # Calculate averages
        results[attack_type] = {
            'clean_acc': sum(clean_accs) / len(clean_accs),
            'attack_success': sum(attack_successes) / len(attack_successes),
            'defense_acc': sum(defense_accs) / len(defense_accs),
            'defense_wr_acc': sum(defense_wr_accs) / len(defense_wr_accs),
            'improvement': (sum(defense_wr_accs) / len(defense_wr_accs)) - (sum(attack_successes) / len(attack_successes))
        }
        
        print(f"{attack_type.upper():<6} | {results[attack_type]['clean_acc']:.4f} | "
              f"{results[attack_type]['attack_success']:.4f} | "
              f"{results[attack_type]['defense_acc']:.4f} | "
              f"{results[attack_type]['defense_wr_acc']:.4f} | "
              f"+{results[attack_type]['improvement']:.4f}")
    
    print("\n=== WEIGHT RANDOMIZATION SUMMARY ===")
    for attack_type in attack_types:
        wr_improvement = results[attack_type]['defense_wr_acc'] - results[attack_type]['defense_acc']
        print(f"{attack_type.upper()}: Defense {results[attack_type]['defense_acc']:.4f} → "
              f"Defense+WR {results[attack_type]['defense_wr_acc']:.4f} "
              f"(Δ={wr_improvement:+.4f})")
    
    print("\n=== COMPLETE DEFENSE SYSTEM READY ===")

if __name__ == "__main__":
    evaluate_complete_defense()