import torch
import torch.nn.functional as F


def model_init(m):
    if isinstance(m, torch.nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        torch.nn.init.zeros_(m.bias)


class HDCModel(torch.nn.Module):
    """
    ShiftHD v2:
      - compositional 2D position encoding
      - geometry-aware token encoding (intensity + gradients)
      - coarse-to-fine shift prototype decoding
      - returns continuous (x, y) in normalized coordinates [0, 1]

    Kept variable names close to your earlier HDCModel for compatibility.
    """

    def __init__(self, input_dim, hyperdimensional_dim, num_classes, imgsz=11):
        super(HDCModel, self).__init__()
        self.hyperdimensional_dim = hyperdimensional_dim
        self.num_classes = num_classes  # kept for compatibility
        self.imgsz = imgsz
        self.input_dim = input_dim

        D = hyperdimensional_dim
        H = imgsz
        W = imgsz

        # ------------------------------------------------------------------
        # 1) GEOMETRY-AWARE LOCAL TOKEN ENCODER
        # ------------------------------------------------------------------
        # Each pixel gets a 3-channel descriptor:
        #   [intensity, grad_x, grad_y]
        # which is projected into HD space.
        self.projection_layer = torch.nn.Linear(3, D)
        self.dropout = torch.nn.Dropout(p=0.10)
        self.batch_norm = torch.nn.BatchNorm1d(D)

        # ------------------------------------------------------------------
        # 2) COMPOSITIONAL 2D POSITION HYPERVECTORS
        # ------------------------------------------------------------------
        # Fixed HDC-style x/y position memories. Position(i,j) = X[i] * Y[j]
        x_memory = torch.randn(H, D)
        y_memory = torch.randn(W, D)
        x_memory = F.normalize(x_memory, p=2, dim=-1)
        y_memory = F.normalize(y_memory, p=2, dim=-1)
        self.register_buffer("x_memory", x_memory)
        self.register_buffer("y_memory", y_memory)

        # Channel-role hypervectors: intensity / gx / gy
        role_intensity = F.normalize(torch.randn(D), p=2, dim=0)
        role_gx = F.normalize(torch.randn(D), p=2, dim=0)
        role_gy = F.normalize(torch.randn(D), p=2, dim=0)
        self.register_buffer("role_intensity", role_intensity)
        self.register_buffer("role_gx", role_gx)
        self.register_buffer("role_gy", role_gy)

        # ------------------------------------------------------------------
        # 3) SHIFT PROTOTYPE MEMORIES (COARSE + FINE)
        # ------------------------------------------------------------------
        # Coarse grid over [0,1]x[0,1]
        self.coarse_bins = 11
        # Fine residual grid over [-r, +r] around coarse prediction
        self.fine_bins = 9

        self.x_shift_memory_coarse = torch.nn.Parameter(torch.randn(self.coarse_bins, D))
        self.y_shift_memory_coarse = torch.nn.Parameter(torch.randn(self.coarse_bins, D))

        self.x_shift_memory_fine = torch.nn.Parameter(torch.randn(self.fine_bins, D))
        self.y_shift_memory_fine = torch.nn.Parameter(torch.randn(self.fine_bins, D))

        # Optional projection heads so the same patch HV can be specialized
        # for coarse and fine matching.
        self.coarse_head = torch.nn.Linear(D, D)
        self.fine_head = torch.nn.Linear(D, D)

        # Fixed coordinate grids
        coarse_axis = torch.linspace(0.0, 1.0, steps=self.coarse_bins)
        fine_step = 1.0 / (self.coarse_bins - 1)
        fine_axis = torch.linspace(-0.5 * fine_step, 0.5 * fine_step, steps=self.fine_bins)

        cy, cx = torch.meshgrid(coarse_axis, coarse_axis, indexing="ij")
        fy, fx = torch.meshgrid(fine_axis, fine_axis, indexing="ij")

        coarse_coords = torch.stack([cx.reshape(-1), cy.reshape(-1)], dim=1)  # [Kc, 2]
        fine_coords = torch.stack([fx.reshape(-1), fy.reshape(-1)], dim=1)      # [Kf, 2]

        self.register_buffer("coarse_coords", coarse_coords)
        self.register_buffer("fine_coords", fine_coords)

        # Keep this variable name for easier compatibility with your earlier code.
        # Here it stores coarse prototypes after construction in forward().
        self.class_representations = None

    def _compute_gradients(self, x_img):
        """
        x_img: [B, H, W]
        returns gx, gy each [B, H, W]
        """
        # Simple centered finite differences using torch.roll
        gx = 0.5 * (torch.roll(x_img, shifts=-1, dims=2) - torch.roll(x_img, shifts=1, dims=2))
        gy = 0.5 * (torch.roll(x_img, shifts=-1, dims=1) - torch.roll(x_img, shifts=1, dims=1))

        # Zero-out wrapped borders so roll does not leak information
        gx[:, :, 0] = 0.0
        gx[:, :, -1] = 0.0
        gy[:, 0, :] = 0.0
        gy[:, -1, :] = 0.0
        return gx, gy

    def _build_position_hv(self):
        """
        Returns compositional 2D position hypervectors [H, W, D]
        position(i,j) = x_memory[i] * y_memory[j]
        """
        pos_hv = self.x_memory[:, None, :] * self.y_memory[None, :, :]
        pos_hv = F.normalize(pos_hv, p=2, dim=-1)
        return pos_hv

    def _encode_patch(self, x):
        """
        x: [B, input_dim]
        Returns patch hypervector [B, D]
        """
        B = x.size(0)
        H = self.imgsz
        W = self.imgsz
        D = self.hyperdimensional_dim

        x_img = x.view(B, H, W)

        # Normalize each patch independently for stability
        x_mean = x_img.mean(dim=(1, 2), keepdim=True)
        x_std = x_img.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        x_img = (x_img - x_mean) / x_std

        gx, gy = self._compute_gradients(x_img)

        # Local descriptor per pixel: [intensity, gx, gy]
        feats = torch.stack([x_img, gx, gy], dim=-1)   # [B, H, W, 3]
        feats = feats.view(B * H * W, 3)

        # Learned local token encoder
        token_hv = self.projection_layer(feats)         # [B*H*W, D]
        token_hv = torch.tanh(token_hv)
        token_hv = self.dropout(token_hv)
        token_hv = token_hv.view(B, H, W, D)

        # Add channel-role structure directly into HDC representation
        role_mix = (
            x_img.unsqueeze(-1) * self.role_intensity.view(1, 1, 1, D)
            + gx.unsqueeze(-1) * self.role_gx.view(1, 1, 1, D)
            + gy.unsqueeze(-1) * self.role_gy.view(1, 1, 1, D)
        )

        # Geometry-aware local feature
        token_hv = token_hv + role_mix

        # Bind with compositional 2D position hypervectors
        pos_hv = self._build_position_hv()              # [H, W, D]
        token_hv = token_hv * pos_hv.unsqueeze(0)       # [B, H, W, D]

        # Weighted bundling:
        # emphasize strong intensity / gradient evidence
        evidence = torch.sqrt(
            x_img.pow(2) + 0.5 * gx.pow(2) + 0.5 * gy.pow(2) + 1e-8
        )                                               # [B, H, W]
        evidence = evidence / (evidence.sum(dim=(1, 2), keepdim=True).clamp_min(1e-6))

        patch_hv = (token_hv * evidence.unsqueeze(-1)).sum(dim=(1, 2))  # [B, D]
        patch_hv = F.normalize(patch_hv, p=2, dim=-1)

        # BN over HD dimensions
        patch_hv = self.batch_norm(patch_hv)
        patch_hv = F.normalize(patch_hv, p=2, dim=-1)
        return patch_hv

    def _build_shift_prototypes(self, x_shift_memory, y_shift_memory):
        """
        Build 2D shift prototypes from compositional x/y shift memories.

        x_shift_memory: [Nx, D]
        y_shift_memory: [Ny, D]

        Returns:
            prototypes: [Nx*Ny, D]
        """
        x_shift_memory = F.normalize(x_shift_memory, p=2, dim=-1)
        y_shift_memory = F.normalize(y_shift_memory, p=2, dim=-1)

        prototypes = x_shift_memory[:, None, :] * y_shift_memory[None, :, :]
        prototypes = prototypes.reshape(-1, self.hyperdimensional_dim)
        prototypes = F.normalize(prototypes, p=2, dim=-1)
        return prototypes

    def forward(self, x):
        # ------------------------------------------------------------------
        # Encode patch into a shift-sensitive hypervector
        # ------------------------------------------------------------------
        patch_hv = self._encode_patch(x)  # [B, D]

        # ------------------------------------------------------------------
        # COARSE SHIFT DECODING
        # ------------------------------------------------------------------
        coarse_query = torch.tanh(self.coarse_head(patch_hv))
        coarse_query = F.normalize(coarse_query, p=2, dim=-1)

        coarse_prototypes = self._build_shift_prototypes(
            self.x_shift_memory_coarse,
            self.y_shift_memory_coarse,
        )  # [Kc, D]

        # Keep compatibility variable name alive
        self.class_representations = coarse_prototypes

        coarse_similarities = torch.matmul(coarse_query, coarse_prototypes.t())  # [B, Kc]
        coarse_weights = F.softmax(12.0 * coarse_similarities, dim=-1)           # sharpen
        coarse_pred = torch.matmul(coarse_weights, self.coarse_coords)            # [B, 2]

        # ------------------------------------------------------------------
        # FINE RESIDUAL DECODING
        # ------------------------------------------------------------------
        fine_query = torch.tanh(self.fine_head(patch_hv))
        fine_query = F.normalize(fine_query, p=2, dim=-1)

        fine_prototypes = self._build_shift_prototypes(
            self.x_shift_memory_fine,
            self.y_shift_memory_fine,
        )  # [Kf, D]

        fine_similarities = torch.matmul(fine_query, fine_prototypes.t())         # [B, Kf]
        fine_weights = F.softmax(16.0 * fine_similarities, dim=-1)
        fine_residual = torch.matmul(fine_weights, self.fine_coords)              # [B, 2]

        # Final coordinate prediction
        pred_coords = coarse_pred + fine_residual
        pred_coords = pred_coords.clamp(0.0, 1.0)

        return pred_coords


class BraggNN(torch.nn.Module):
    """
    Drop-in replacement for your BraggNN wrapper.
    Returns continuous (x, y) coordinates in normalized range [0, 1].
    """

    def __init__(self, imgsz, fcsz=(1000,)):
        super().__init__()
        input_dim = imgsz * imgsz
        hyperdimensional_dim = fcsz[0]
        num_classes = 2  # kept for compatibility

        self.hdc_model = HDCModel(
            input_dim=input_dim,
            hyperdimensional_dim=hyperdimensional_dim,
            num_classes=num_classes,
            imgsz=imgsz,
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten input
        x = self.hdc_model(x)
        return x


if __name__ == "__main__":
    input_sample = torch.randn(10, 1, 11, 11)
    model = BraggNN(imgsz=11, fcsz=(1000,))
    model.apply(model_init)
    output = model(input_sample)
    print("output shape:", output.shape)   # [10, 2]
    print(output[:3])