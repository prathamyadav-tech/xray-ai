from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

train_data = datasets.ImageFolder(
    root="C:/projects/X-Ray Datasets",
    transform=transform
)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)

print(train_data.classes)      # ['ABNORMAL', 'NORMAL']
print(len(train_data))