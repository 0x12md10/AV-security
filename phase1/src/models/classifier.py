import torch
import torch.nn as nn
import torch.nn.functional as F

class TrafficSignCNN(nn.Module):
    """
    A Convolutional Neural Network (CNN) for classifying traffic signs.
    This architecture is similar to what's commonly used for GTSRB.
    """
    def __init__(self, num_classes=43):
        """
        Args:
            num_classes (int): Number of output classes. Default 43 for GTSRB.
        """
        super(TrafficSignCNN, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)  # Input: 3x64x64, Output: 32x64x64
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1) # Output: 64x64x64
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1) # Output: 128x64x64
        
        # Batch normalization layers
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        
        # Max pooling layer (used multiple times)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)  # Reduces spatial dimensions by half
        
        # Calculate the size of the flattened features after convolutions and pooling
        # After 3 pooling layers: 64x64 -> 32x32 -> 16x16 -> 8x8
        self.flattened_size = 128 * 8 * 8  # 128 channels * 8x8 feature map
        
        # Fully connected layers
        self.fc1 = nn.Linear(self.flattened_size, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        """
        Forward pass of the network.
        
        Args:
            x (torch.Tensor): Input tensor of shape [batch_size, 3, 64, 64]
            
        Returns:
            torch.Tensor: Output logits of shape [batch_size, num_classes]
        """
        # Convolutional block 1
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # Output: 32x32x32
        
        # Convolutional block 2
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # Output: 64x16x16
        
        # Convolutional block 3
        x = self.pool(F.relu(self.bn3(self.conv3(x))))  # Output: 128x8x8
        
        # Flatten the features for fully connected layers
        x = x.view(-1, self.flattened_size)  # Flatten to [batch_size, 128*8*8]
        
        # Fully connected layers with dropout
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        x = self.fc3(x)  # No activation here - we'll use CrossEntropyLoss which includes Softmax
        
        return x

    def count_parameters(self):
        """
        Count the number of trainable parameters in the model.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

# Simple test function to verify the model works
if __name__ == "__main__":
    # Create a model instance
    model = TrafficSignCNN(num_classes=43)
    
    # Print model architecture
    print("Model Architecture:")
    print(model)
    
    # Print number of parameters
    print(f"\nNumber of trainable parameters: {model.count_parameters():,}")
    
    # Test with a sample input
    sample_input = torch.randn(4, 3, 64, 64)  # Batch of 4 images
    output = model(sample_input)
    
    print(f"\nInput shape: {sample_input.shape}")
    print(f"Output shape: {output.shape}")  # Should be [4, 43]
    print(f"Output logits for first sample: {output[0][:5]}...")  # Show first 5 values