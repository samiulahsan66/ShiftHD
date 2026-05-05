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
        self.dropout = torch.nn.Dropout(p=0.3)  # Optional dropout for regularization
        self.class_representations = torch.nn.Parameter(torch.randn(num_classes, hyperdimensional_dim))

    def forward(self, x):
        x = self.projection_layer(x)
        x = self.dropout(x)  # Apply dropout if needed
        x = torch.sign(x)  # Binarize
        x = F.normalize(x, p=2, dim=-1)  # Normalize
        similarities = torch.matmul(x, self.class_representations.t())
        return similarities

class BraggNN(torch.nn.Module):
    def __init__(self, imgsz, low_hyperdimensional_dim=5000, high_hyperdimensional_dim=5000):
        super().__init__()
        self.input_dim = imgsz * imgsz
        self.num_classes = 2
        self.low_hyperdimensional_dim = low_hyperdimensional_dim
        self.high_hyperdimensional_dim = high_hyperdimensional_dim
        self.hdc_model = self.create_hdc_model(self.low_hyperdimensional_dim)  # Initialize with low dim for compatibility

    def create_hdc_model(self, hyperdimensional_dim):
        model = HDCModel(input_dim=self.input_dim, hyperdimensional_dim=hyperdimensional_dim, num_classes=self.num_classes)
        model.apply(model_init)  # Initialize the model weights and biases
        return model

    def forward(self, x):
        # Check for peak detection or minimal data to adjust hyperdimensional_dim
        if self.detect_peak(x):
            self.hdc_model = self.create_hdc_model(self.high_hyperdimensional_dim)
        else:
            self.hdc_model = self.create_hdc_model(self.low_hyperdimensional_dim)

        x = x.view(x.size(0), -1)  # Flatten input
        x = self.hdc_model(x)
        return x

    def detect_peak(self, x):
        # Implement your peak detection logic here
        # Return True if a peak is detected, otherwise return False
        # For demonstration, we'll use a simple threshold
        return x.max() > 1

if __name__ == "__main__":
    input_sample = torch.randn(10, 1, 28, 28)  # Example input
    model = BraggNN(imgsz=28)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # Define optimizer with model parameters
    output = model(input_sample)
    print(output)
    print(x.max)
