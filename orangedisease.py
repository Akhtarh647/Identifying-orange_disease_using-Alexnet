

import os
import zipfile
import shutil
import random
from glob import glob
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score

# -------------------------------
# Step 1: Unzip dataset
# -------------------------------
zip_file = "OrangeData.zip"
extract_dir = "OrangeData"

if not os.path.exists(extract_dir):
    print("Unzipping dataset...")
    with zipfile.ZipFile(zip_file, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
    print("Unzipping done.")
else:
    print("Dataset already extracted.")

# Correcting the paths to the nested directories
train_path = os.path.join(extract_dir, "OrangeData", "train")
test_path = os.path.join(extract_dir, "OrangeData", "test")


# -------------------------------
# Step 2: Create synthetic class
# -------------------------------
def recursive_find_images(folder):
    imgs = []
    supported_extensions = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(supported_extensions):
                imgs.append(os.path.join(root, f))
    return imgs

def create_synthetic_class(data_path, class_name="synthetic", num_samples=10):
    new_class_path = os.path.join(data_path, class_name)
    os.makedirs(new_class_path, exist_ok=True)

    existing_classes = [d for d in os.listdir(data_path)
                        if os.path.isdir(os.path.join(data_path, d)) and d != class_name]

    for cls in existing_classes:
        cls_path = os.path.join(data_path, cls)
        images = recursive_find_images(cls_path)

        sample_images = random.sample(images, min(num_samples, len(images)))
        for img in sample_images:
            dst = os.path.join(new_class_path, f"{cls}_{os.path.basename(img)}")
            shutil.copy(img, dst)

create_synthetic_class(train_path, "synthetic")
create_synthetic_class(test_path, "synthetic")

print("Synthetic classes created in train and test.")

# -------------------------------
# Step 3: Data transforms
# -------------------------------
input_size = 224
batch_size = 8

train_transform = transforms.Compose([
    transforms.Resize((input_size, input_size)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(degrees=0, translate=(0.1,0.1)),  # translation like MATLAB
    transforms.ToTensor()
])

val_transform = transforms.Compose([
    transforms.Resize((input_size, input_size)),
    transforms.ToTensor()
])

# -------------------------------
# Step 4: Dataset + Dataloaders
# -------------------------------
train_dataset = datasets.ImageFolder(train_path, transform=train_transform)
val_dataset = datasets.ImageFolder(test_path, transform=val_transform) # Using test set as validation

class_names = train_dataset.classes
print("Classes:", class_names)


train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)


# -------------------------------
# Step 5: Visualize training images
# -------------------------------
images, labels = next(iter(train_loader))
plt.figure(figsize=(6,6))
for i in range(min(16, len(images))):
    plt.subplot(4,4,i+1)
    plt.imshow(images[i].permute(1,2,0))
    plt.title(class_names[labels[i]])
    plt.axis("off")
plt.suptitle("Sample Training Images")
plt.show()

# -------------------------------
# Step 6: Load AlexNet + modify
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

net = models.alexnet(weights=models.AlexNet_Weights.DEFAULT)
for param in net.parameters():
    param.requires_grad = True

num_classes = len(class_names)
net.classifier[6] = nn.Linear(net.classifier[6].in_features, num_classes)
net = net.to(device)

# -------------------------------
# Step 7: Training setup
# -------------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=1e-4, momentum=0.9)
num_epochs = 15

# -------------------------------
# Step 8: Training loop
# -------------------------------
best_acc = 0.0
for epoch in range(num_epochs):
    net.train()
    running_loss = 0.0
    for imgs, lbls in train_loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        optimizer.zero_grad()
        outputs = net(imgs)
        loss = criterion(outputs, lbls)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    # Validation
    net.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, lbls in val_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            outputs = net(imgs)
            _, preds = outputs.max(1)
            y_true.extend(lbls.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    acc = accuracy_score(y_true, y_pred)
    print(f"Epoch {epoch+1}/{num_epochs} - Loss: {running_loss/len(train_loader):.4f} - Val Acc: {acc*100:.2f}%")
    if acc > best_acc:
        best_acc = acc
        torch.save(net.state_dict(), "best_alexnet_oranges.pth")

# -------------------------------
# Step 9: Evaluate + Confusion Matrix
# -------------------------------
net.load_state_dict(torch.load("best_alexnet_oranges.pth"))
net.eval()

y_true, y_pred = [], []
with torch.no_grad():
    for imgs, lbls in val_loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        outputs = net(imgs)
        _, preds = outputs.max(1)
        y_true.extend(lbls.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())

acc = accuracy_score(y_true, y_pred)
print(f"Validation Accuracy: {acc*100:.2f}%")

cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
plt.title("Confusion Matrix")
plt.show()

# -------------------------------
# Step 10: Show predictions
# -------------------------------
fig, axes = plt.subplots(2,2, figsize=(8,8))
for i, ax in enumerate(axes.flatten()):
    img, label = val_dataset[i]
    ax.imshow(img.permute(1,2,0))
    with torch.no_grad():
        pred = net(img.unsqueeze(0).to(device)).argmax(1).item()
    ax.set_title(f"Pred: {class_names[pred]}")
    ax.axis("off")
plt.suptitle("Sample Predictions")
plt.show()



# Save the trained PyTorch model weights
torch.save(alexnet.state_dict(), "coins_model.pth")
print("Model weights saved to oranges_disease_model.pth")

import pickle
import os

# Save the class names using pickle
class_names_save_path = "Orange_Disease.pkl"
with open(class_names_save_path, 'wb') as f:
    pickle.dump(classes, f) # Corrected variable name to 'classes'
print(f"Class names saved to {class_names_save_path}")