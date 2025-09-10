import torch
from torch.utils.data import DataLoader
import sys
from pathlib import Path

# Add the current directory to Python path
sys.path.append(str(Path(__file__).parent))

from src.utils.attack_utils import create_attack_dataset
from src.models.classifier import TrafficSignCNN
from src.utils.data_loader import GTSRB_Dataset, data_transforms

def main():
    # Load your trained model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = TrafficSignCNN(num_classes=43)
    model.load_state_dict(torch.load('../saved_models/classifier_base.pth', map_location=device, weights_only=True))
    
    # Create dataloader for training data
    dataset = GTSRB_Dataset(root_dir='../data/GTSRB/Training', transform=data_transforms['train'])
    dataloader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=2)
    
    # Generate adversarial dataset using PGD attack (stronger attack)
    print("Generating adversarial examples with PGD attack...")
    create_attack_dataset(model, dataloader, attack_type='pgd', epsilon=0.3)
    
    print("Adversarial dataset generation complete!")

if __name__ == "__main__":
    main()