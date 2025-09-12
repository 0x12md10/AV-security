import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os
import sys
from pathlib import Path
import time

# Add the current directory to Python path
sys.path.append(str(Path(__file__).parent))

from src.models.unet import UNetDenoiser
from src.models.classifier import TrafficSignCNN

def train_unet():
    # Set device - prioritize GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Load adversarial dataset - KEEP ON CPU for now
    attack_data = torch.load('data/attacks/adversarial_dataset_pgd_0.3.pt', weights_only=True)
    clean_images = attack_data['clean_images']
    adversarial_images = attack_data['adversarial_images']
    
    print(f"Loaded adversarial dataset:")
    print(f"  Clean images: {clean_images.shape}")
    print(f"  Adversarial images: {adversarial_images.shape}")
    
    # Create dataset and dataloader - keep data on CPU, let DataLoader handle GPU transfer
    dataset = TensorDataset(adversarial_images, clean_images)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    # Use more workers and pin memory for GPU (this will automatically move data to GPU)
    num_workers = 4 if torch.cuda.is_available() else 2
    pin_memory = torch.cuda.is_available()
    
    train_loader = DataLoader(train_dataset, batch_size=128 if torch.cuda.is_available() else 64, 
                             shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=128 if torch.cuda.is_available() else 64, 
                           shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Batch size: {train_loader.batch_size}")
    print(f"Pin memory: {pin_memory}")
    
    # Initialize U-Net model and move to GPU
    model = UNetDenoiser().to(device)
    criterion = nn.MSELoss()  # Pixel-wise reconstruction loss
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    print(f"\nStarting U-Net training on {device}...")
    
    # Training loop
    num_epochs = 20
    for epoch in range(num_epochs):
        epoch_start_time = time.time()
        
        # Training
        model.train()
        train_loss = 0.0
        
        for batch_idx, (adv_images, clean_images) in enumerate(train_loader):
            # Move data to GPU (DataLoader with pin_memory=True makes this fast)
            adv_images = adv_images.to(device, non_blocking=True)
            clean_images = clean_images.to(device, non_blocking=True)
            
            # Forward pass
            reconstructed = model(adv_images)
            loss = criterion(reconstructed, clean_images)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            if batch_idx % 50 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx}/{len(train_loader)}], Loss: {loss.item():.6f}')
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for adv_images, clean_images in val_loader:
                adv_images = adv_images.to(device)
                clean_images = clean_images.to(device)
                reconstructed = model(adv_images)
                loss = criterion(reconstructed, clean_images)
                val_loss += loss.item()
        
        # Update learning rate
        scheduler.step()
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        epoch_time = time.time() - epoch_start_time
        
        print(f'Epoch [{epoch+1}/{num_epochs}] - {epoch_time:.2f}s - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')
    
    # Save trained U-Net
    os.makedirs('saved_models', exist_ok=True)
    torch.save(model.state_dict(), 'saved_models/unet_denoiser.pth')
    print(f"U-Net model saved to saved_models/unet_denoiser.pth")
    
    return model

if __name__ == "__main__":
    train_unet()