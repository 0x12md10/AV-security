import torch
from torch.utils.data import DataLoader
import sys
from pathlib import Path
import argparse
from src.utils.attack_utils import create_attack_dataset

# Add the current directory to Python path
sys.path.append(str(Path(__file__).parent))

from src.utils.attack_utils import create_attack_dataset
from src.models.classifier import TrafficSignCNN
from src.utils.data_loader import GTSRB_Dataset, data_transforms

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Generate adversarial attack datasets')
    parser.add_argument('--attack', type=str, default='pgd', 
                       choices=['pgd', 'fgsm', 'bim'], help='Attack type to generate')
    parser.add_argument('--epsilon', type=float, default=0.3, help='Attack strength')
    args = parser.parse_args()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    model = TrafficSignCNN(num_classes=43)
    model.load_state_dict(torch.load('../saved_models/classifier_base.pth', 
                                   map_location=device, weights_only=True))
    
    # Create dataloader
    dataset = GTSRB_Dataset(root_dir='../data/GTSRB/Training', transform=data_transforms['train'])
    dataloader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=2)
    
    # Generate adversarial dataset
    print(f"Generating adversarial examples with {args.attack.upper()} attack...")
    create_attack_dataset(model, dataloader, attack_type=args.attack, epsilon=args.epsilon)
    
    print(f"{args.attack.upper()} adversarial dataset generation complete!")

if __name__ == "__main__":
    main()