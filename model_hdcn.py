import torch
import torch.nn.functional as F

def model_init(m):
    if isinstance(m, torch.nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        torch.nn.init.zeros_(m.bias)

class HDCModel(torch.nn.Module):
    def __init__(self, input_dim, hyperdimensional_dim, num_classes):
        super(HDCModel, self).__init__()
        self.hyperdimensional_dim = hyperdimensional_dim
        self.num_classes = num_classes
        self.projection_layer = torch.nn.Linear(input_dim, hyperdimensional_dim)
        self.dropout = torch.nn.Dropout(p=0.3)  # Adding dropout
        self.batch_norm = torch.nn.BatchNorm1d(hyperdimensional_dim)  # Adding batch normalization
        self.class_representations = torch.nn.Parameter(torch.randn(num_classes, hyperdimensional_dim))

    def forward(self, x):
        x = self.projection_layer(x)
        x = self.dropout(x)  # Apply dropout
        x = torch.sign(x)  # Binarize
        x = F.normalize(x, p=2, dim=-1)  # Normalize
        x = self.batch_norm(x)  # Apply batch normalization
        similarities = torch.matmul(x, self.class_representations.t())
        return similarities

class BraggNN(torch.nn.Module):
    def __init__(self, imgsz, fcsz=(10000)):
        super().__init__()
        input_dim = imgsz * imgsz
        hyperdimensional_dim = fcsz[0]
        num_classes = 2
        self.hdc_model = HDCModel(input_dim=input_dim, hyperdimensional_dim=hyperdimensional_dim, num_classes=num_classes)

    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten input
        x = self.hdc_model(x)
        return x

if __name__ == "__main__":
    input_sample = torch.randn(10, 1, 28, 28)  # Example input
    model = BraggNN(imgsz=28)
    output = model(input_sample)
    print(output)
