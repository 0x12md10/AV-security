import torch
import torch.nn as nn
import torch.nn.functional as F

class UNetDenoiser(nn.Module):
    """
    U-Net architecture for adversarial example denoising.
    Input: adversarial image [3, 64, 64]
    Output: cleaned image [3, 64, 64]
    """
    def __init__(self):
        super(UNetDenoiser, self).__init__()
        
        # Encoder (downsampling)
        self.enc1 = self._block(3, 64)
        self.enc2 = self._block(64, 128)
        self.enc3 = self._block(128, 256)
        self.enc4 = self._block(256, 512)
        
        # Decoder (upsampling)
        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = self._block(512, 256)  # 256 (from upconv) + 256 (skip) = 512
        
        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = self._block(256, 128)  # 128 (from upconv) + 128 (skip) = 256
        
        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = self._block(128, 64)   # 64 (from upconv) + 64 (skip) = 128
        
        # Final output layer
        self.final = nn.Sequential(
            nn.Conv2d(64, 3, kernel_size=1),
            nn.Tanh()  # Output in [-1, 1] range
        )
        
        # Pooling
        self.pool = nn.MaxPool2d(2)
        
    def _block(self, in_channels, out_channels):
        """Helper function to create convolutional blocks"""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)      # [3, 64, 64] -> [64, 64, 64]
        e2 = self.enc2(self.pool(e1))  # -> [128, 32, 32]
        e3 = self.enc3(self.pool(e2))  # -> [256, 16, 16]
        e4 = self.enc4(self.pool(e3))  # -> [512, 8, 8]
        
        # Decoder with skip connections
        d3 = self.upconv3(e4)  # [512, 8, 8] -> [256, 16, 16]
        d3 = torch.cat([d3, e3], dim=1)  # -> [512, 16, 16]
        d3 = self.dec3(d3)     # -> [256, 16, 16]
        
        d2 = self.upconv2(d3)  # [256, 16, 16] -> [128, 32, 32]
        d2 = torch.cat([d2, e2], dim=1)  # -> [256, 32, 32]
        d2 = self.dec2(d2)     # -> [128, 32, 32]
        
        d1 = self.upconv1(d2)  # [128, 32, 32] -> [64, 64, 64]
        d1 = torch.cat([d1, e1], dim=1)  # -> [128, 64, 64]
        d1 = self.dec1(d1)     # -> [64, 64, 64]
        
        output = self.final(d1)  # -> [3, 64, 64]
        
        return output

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

# Test the U-Net
if __name__ == "__main__":
    model = UNetDenoiser()
    print("U-Net Architecture:")
    print(model)
    print(f"\nNumber of parameters: {model.count_parameters():,}")
    
    # Test with sample input
    sample_input = torch.randn(4, 3, 64, 64)
    output = model(sample_input)
    print(f"\nInput shape: {sample_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min().item():.3f}, {output.max().item():.3f}]")