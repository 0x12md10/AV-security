import torch
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from src.models.classifier import TrafficSignCNN
from src.utils.attack_utils import add_weight_randomization

def test_weight_randomization():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    model = TrafficSignCNN(num_classes=43).to(device)
    model.load_state_dict(torch.load('../saved_models/classifier_base.pth', map_location=device, weights_only=True))
    
    print("Testing Weight Randomization...")
    print(f"Initial model accuracy: ~99.64%")
    
    # Test different noise levels
    for noise_std in [0.001, 0.005, 0.01, 0.02]:
        print(f"\n--- Testing noise_std = {noise_std} ---")
        
        # Reset model to original state
        model.load_state_dict(torch.load('../saved_models/classifier_base.pth', map_location=device, weights_only=True))
        
        # Apply weight randomization
        add_weight_randomization(model, noise_std=noise_std, verbose=True)
        
        # Quick accuracy test
        from src.utils.data_loader import GTSRB_Dataset, data_transforms
        dataset = GTSRB_Dataset(root_dir='../data/GTSRB/Training', transform=data_transforms['test'])
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=True)
        
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in dataloader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                if total >= 512:  # Test on 512 samples
                    break
        
        accuracy = 100. * correct / total
        print(f"  Accuracy after randomization: {accuracy:.2f}%")
        print(f"  Accuracy drop: {99.64 - accuracy:.2f}%")

if __name__ == "__main__":
    test_weight_randomization()