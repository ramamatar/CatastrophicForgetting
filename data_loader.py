import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset

class TaskDataset(Dataset):
    """
    Veri setinin etiketlerine offset ekler.
    Örn: CIFAR için offset=10 verilirse etiketler 10-19 olur.
    """
    def __init__(self, dataset, label_offset=0):
        self.dataset = dataset
        self.label_offset = label_offset

    def __getitem__(self, index):
        img, target = self.dataset[index]
        return img, target + self.label_offset

    def __len__(self):
        return len(self.dataset)

def get_dataloaders(batch_size=64, root='./data'):
    # VAE Sigmoid çıkışı ile uyumlu olması için verileri [0, 1] aralığında tutuyoruz.
    # Normalizasyon karmaşasını önlemek için ToTensor yeterli.
    
    cifar_transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    mnist_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
    ])

    print("Veri setleri hazırlanıyor...")
    
    # Task 1: MNIST (Labels 0-9)
    train_mnist = datasets.MNIST(root=root, train=True, download=True, transform=mnist_transform)
    test_mnist = datasets.MNIST(root=root, train=False, download=True, transform=mnist_transform)
    
    train_mnist_set = TaskDataset(train_mnist, label_offset=0)
    test_mnist_set = TaskDataset(test_mnist, label_offset=0)

    # Task 2: CIFAR-10 (Labels 10-19)
    train_cifar = datasets.CIFAR10(root=root, train=True, download=True, transform=cifar_transform)
    test_cifar = datasets.CIFAR10(root=root, train=False, download=True, transform=cifar_transform)
    
    train_cifar_set = TaskDataset(train_cifar, label_offset=10)
    test_cifar_set = TaskDataset(test_cifar, label_offset=10)

    loaders = {
        'task1_train': DataLoader(train_mnist_set, batch_size=batch_size, shuffle=True),
        'task1_test': DataLoader(test_mnist_set, batch_size=batch_size, shuffle=False),
        'task2_train': DataLoader(train_cifar_set, batch_size=batch_size, shuffle=True),
        'task2_test': DataLoader(test_cifar_set, batch_size=batch_size, shuffle=False)
    }
    
    return loaders