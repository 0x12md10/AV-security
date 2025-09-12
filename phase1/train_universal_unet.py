import torch
from torch.utils.data import DataLoader, ConcatDataset, TensorDataset
import sys
from pathlib import Path
import time
import os

sys.path.append(str(Path(__file__).parent))

from src.models.unet import UNetDenoiser

def create_universal_dataset():
    """Combine datasets from all attack types - ensure no gradients"""
    datasets = []
    attack_types = ['pgd', 'fgsm', 'bim']
    
    for attack_type in attack_types:
        try:
            attack_data = torch.load(f'data/attacks/adversarial_dataset_{attack_type}_0.3.pt', weights_only=True)
            
            # Ensure tensors are detached and don't require grad
            adv_images = attack_data['adversarial_images'].detach().requires_grad_(False)
            clean_images = attack_data['clean_images'].detach().requires_grad_(False)
            
            dataset = TensorDataset(adv_images, clean_images)
            datasets.append(dataset)
            print(f"Loaded {attack_type.upper()} dataset: {len(dataset)} samples")
        except FileNotFoundError:
            print(f"Warning: {attack_type.upper()} dataset not found.")
    
    if not datasets:
        raise ValueError("No attack datasets found!")
    
    universal_dataset = ConcatDataset(datasets)
    print(f"Universal dataset created with {len(universal_dataset)} total samples")
    return universal_dataset

def detach_batch(batch):
    """Safely detach gradients from a batch"""
    adv_images, clean_images = batch
    return adv_images.detach(), clean_images.detach()

def train_universal_unet():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA version: {torch.version.cuda}")
    
    # Create universal dataset
    universal_dataset = create_universal_dataset()
    
    # Split dataset
    train_size = int(0.8 * len(universal_dataset))
    val_size = len(universal_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(universal_dataset, [train_size, val_size])
    
    # DataLoader settings
    pin_memory = torch.cuda.is_available()
    num_workers = 4 if torch.cuda.is_available() else 2
    
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, 
                             num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False,
                           num_workers=num_workers, pin_memory=pin_memory)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Initialize U-Net
    model = UNetDenoiser().to(device)
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    print("Training Universal U-Net on mixed attack data...")
    
    # Training loop
    num_epochs = 20
    for epoch in range(num_epochs):
        epoch_start = time.time()
        model.train()
        train_loss = 0.0
        
        for batch_idx, batch in enumerate(train_loader):
            # Safely detach gradients from batch
            adv_images, clean_images = detach_batch(batch)
            
            # Move to device
            adv_images = adv_images.to(device, non_blocking=pin_memory)
            clean_images = clean_images.to(device, non_blocking=pin_memory)
            
            # Forward pass
            reconstructed = model(adv_images)
            loss = criterion(reconstructed, clean_images)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            if batch_idx % 100 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx}/{len(train_loader)}], Loss: {loss.item():.6f}')
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                adv_images, clean_images = detach_batch(batch)
                adv_images = adv_images.to(device)
                clean_images = clean_images.to(device)
                reconstructed = model(adv_images)
                loss = criterion(reconstructed, clean_images)
                val_loss += loss.item()
        
        scheduler.step()
        epoch_time = time.time() - epoch_start
        
        print(f'Epoch [{epoch+1}/{num_epochs}] - {epoch_time:.1f}s - '
              f'Train Loss: {train_loss/len(train_loader):.6f}, '
              f'Val Loss: {val_loss/len(val_loader):.6f}')
    
    # Save universal U-Net
    os.makedirs('saved_models', exist_ok=True)
    torch.save(model.state_dict(), 'saved_models/unet_universal.pth')
    print("Universal U-Net saved to saved_models/unet_universal.pth")

if __name__ == "__main__":
    train_universal_unet()