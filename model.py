import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np

# Классы (5 классов из Flowers Recognition)
CLASS_NAMES = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']

def load_model(model_path):
    num_classes = 5  # 5 классов
    model = models.resnet18(pretrained=False)  # Не pretrained, т.к. дообучена
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    return model, transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ]), CLASS_NAMES

def predict(model, transform, image_bytes, class_names):
    image = Image.open(image_bytes).convert('RGB')
    image = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(image)
        probabilities = nn.functional.softmax(outputs[0], dim=0)
        predicted_idx = np.argmax(probabilities)
        predicted_class = class_names[predicted_idx]
        max_prob = probabilities[predicted_idx].item()
        all_probs = {cls: prob.item() for cls, prob in zip(class_names, probabilities) if prob > 0.01}  # Только значимые
    return predicted_class, max_prob, all_probs