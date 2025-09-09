import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import os
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

class GTSRB_Dataset(Dataset):
    """
    A custom Dataset class for the GTSRB (German Traffic Sign Recognition Benchmark) dataset.
    This class handles loading images, cropping based on ROI annotations, and applying transforms.
    """
    def __init__(self, root_dir, transform=None, mode='train'):
        """
        Args:
            root_dir (string): Path to the root GTSRB directory (e.g., 'data/gtsrb/Training').
                               This directory should contain the 43 class subfolders ('00000', '00001', ... '00042').
            transform (callable, optional): Transform to be applied on a cropped sample.
            mode (string): 'train' or 'test'. (For now, we assume we are working with the training set).
        """
        self.root_dir = root_dir
        self.transform = transform
        self.mode = mode
        self.images = []   # List to store full paths to images
        self.labels = []   # List to store corresponding labels
        self.boxes = []    # List to store ROI boxes for cropping [x1, y1, x2, y2]

        # Iterate through all class directories (00xxx - 04xxx)
        for class_dir in sorted(os.listdir(root_dir)):
            class_path = os.path.join(root_dir, class_dir)
            # Check if it's a directory and its name is a number (like '00000')
            if os.path.isdir(class_path) and class_dir.isdigit():
                class_id = int(class_dir)
                
                # The annotation file for this class is inside the class directory
                annotation_file = os.path.join(class_path, f'GT-{class_dir}.csv')
                # Check if the annotation file exists before trying to read it
                if not os.path.exists(annotation_file):
                    print(f"Warning: Annotation file not found for class {class_dir}: {annotation_file}")
                    continue
                    
                annotations = pd.read_csv(annotation_file, delimiter=';')

                # Iterate through each row in the class's CSV file
                for _, row in annotations.iterrows():
                    img_name = row['Filename']
                    img_path = os.path.join(class_path, img_name)
                    
                    # Check if the image file exists before adding it
                    if not os.path.exists(img_path):
                        print(f"Warning: Image file not found: {img_path}")
                        continue
                    
                    # Get the ROI (Region of Interest) to crop the sign
                    roi_x1 = row['Roi.X1']
                    roi_y1 = row['Roi.Y1']
                    roi_x2 = row['Roi.X2']
                    roi_y2 = row['Roi.Y2']
                    roi_box = [roi_x1, roi_y1, roi_x2, roi_y2]

                    # Append the data to our lists
                    self.images.append(img_path)
                    self.labels.append(class_id)
                    self.boxes.append(roi_box)

        print(f"GTSRB Dataset ({mode}) loaded successfully with {len(self.images)} samples.")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        """
        Loads and returns a sample (image, label) from the dataset at the given index.
        """
        # Load the image
        image = Image.open(self.images[idx])
        label = self.labels[idx]
        box = self.boxes[idx]

        # Crop the image to the ROI *before* applying any other transforms
        # This focuses the model on the traffic sign itself.
        image = image.crop(box)

        if self.transform:
            image = self.transform(image)

        return image, label

    def visualize_sample(self, idx):
        """
        A helper method to visualize a sample from the dataset.
        Useful for debugging and ensuring the data loading is correct.
        """
        image, label = self.__getitem__(idx)
        
        # Convert tensor back to PIL Image for plotting if it's a tensor
        # FIX: Use torch.is_tensor() instead of transforms.functional.is_tensor
        if torch.is_tensor(image):
            # Convert from (C, H, W) tensor to (H, W, C) numpy array for plotting
            image = image.permute(1, 2, 0).numpy()
            # If the image was normalized, we might need to denormalize it for display
            # For now, since we're not normalizing, we can just clip values to [0, 1]
            image = image.clip(0, 1)
        else:
            # If it's already a PIL Image, convert to numpy array
            image = np.array(image)
        
        plt.figure(figsize=(5, 5))
        plt.imshow(image)
        plt.title(f"Label: {label}\nPath: {os.path.basename(self.images[idx])}")
        plt.axis('off')
        plt.show()

# Define your standard transforms
data_transforms = {
    'train': transforms.Compose([
        transforms.Resize((64, 64)),  # Resize the cropped sign to a fixed size
        transforms.ToTensor(),
        # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # Uncomment later
    ]),
    'test': transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]),
}

# Example usage and test function
if __name__ == '__main__':
    # This block only runs if you execute this script directly, not when you import it.
    print("Testing the GTSRB Data Loader...")
    
    # Initialize the dataset
    dataset = GTSRB_Dataset(
        root_dir=r'C:\project work\data\gtsrb\Training', # Adjust this path to your actual data location!
        transform=data_transforms['train'],
        mode='train'
    )
    
    # Create a DataLoader
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    # Get one batch
    data_iter = iter(dataloader)
    images, labels = next(data_iter)
    
    print(f"Batch of images shape: {images.shape}") # Should be [batch_size, 3, 64, 64]
    print(f"Batch of labels: {labels.tolist()}")    # Should be a list of 4 integers
    
    # Visualize the first sample in the dataset
    print("\nVisualizing the first sample:")
    dataset.visualize_sample(0)