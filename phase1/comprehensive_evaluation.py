# comprehensive_evaluation.py
import torch
from torch.utils.data import DataLoader
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from src.models.unet import UNetDenoiser
from src.models.classifier import TrafficSignCNN
from src.utils.data_loader import GTSRB_Dataset, data_transforms
from src.utils.attack_utils import AttackGenerator

def comprehensive_evaluation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load models
    classifier = TrafficSignCNN(num_classes=43).to(device)
    classifier.load_state_dict(torch.load('../saved_models/classifier_base.pth', map_location=device, weights_only=True))
    classifier.eval()
    
    unet = UNetDenoiser().to(device)
    unet.load_state_dict(torch.load('../saved_models/unet_denoiser.pth', map_location=device, weights_only=True))
    unet.eval()
    
    # Test on multiple batches for statistical significance
    dataset = GTSRB_Dataset(root_dir='../data/GTSRB/Training', transform=data_transforms['test'])
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    # Test multiple attack types
    attack_types = ['fgsm', 'pgd', 'bim']
    attack_generator = AttackGenerator(classifier, device=device)
    
    results = {}
    
    for attack_type in attack_types:
        print(f"\n{'='*50}")
        print(f"Testing {attack_type.upper()} attack")
        print(f"{'='*50}")
        
        clean_accs, attack_successes, defense_accs = [], [], []
        
        # Test on 5 batches for each attack type
        for i, (images, labels) in enumerate(dataloader):
            if i >= 5:  # Test on 5 batches (320 images total)
                break
                
            # Generate attacks
            adv_images = attack_generator.generate_attack(images, labels, attack_type, 0.3)
            
            with torch.no_grad():
                # Clean images
                clean_preds = classifier(images.to(device)).argmax(dim=1)
                clean_acc = (clean_preds == labels.to(device)).float().mean()
                
                # Adversarial images
                adv_preds = classifier(adv_images).argmax(dim=1)
                attack_success = (adv_preds != labels.to(device)).float().mean()
                
                # Defended images
                cleaned_images = unet(adv_images)
                defended_preds = classifier(cleaned_images).argmax(dim=1)
                defense_acc = (defended_preds == labels.to(device)).float().mean()
            
            clean_accs.append(clean_acc.item())
            attack_successes.append(attack_success.item())
            defense_accs.append(defense_acc.item())
            
            print(f"Batch {i}: Clean={clean_acc:.3f}, Attack={attack_success:.3f}, Defense={defense_acc:.3f}")
        
        # Calculate averages
        results[attack_type] = {
            'clean_acc': sum(clean_accs) / len(clean_accs),
            'attack_success': sum(attack_successes) / len(attack_successes),
            'defense_acc': sum(defense_accs) / len(defense_accs),
            'improvement': (sum(defense_accs) / len(defense_accs)) - (sum(attack_successes) / len(attack_successes))
        }
    
    # Print comprehensive results
    print(f"\n{'='*60}")
    print("COMPREHENSIVE DEFENSE EVALUATION RESULTS")
    print(f"{'='*60}")
    
    for attack_type, metrics in results.items():
        print(f"\n{attack_type.upper():<6} | Clean: {metrics['clean_acc']:.3f} | "
              f"Attack: {metrics['attack_success']:.3f} | "
              f"Defense: {metrics['defense_acc']:.3f} | "
              f"Improvement: {metrics['improvement']:+.3f}")

if __name__ == "__main__":
    comprehensive_evaluation()