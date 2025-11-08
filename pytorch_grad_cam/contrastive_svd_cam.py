import torch
import torch.nn.functional as F
import numpy as np
from pytorch_grad_cam.base_cam import BaseCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import scale_cam_image

class ContrastiveSVD_CAM(BaseCAM):
    def __init__(self, model, target_layers, top_k=1, **kwargs):
        # This CAM variant requires custom gradient handling, so we disable
        # the default gradient computation in the base class.
        super(ContrastiveSVD_CAM, self).__init__(model, target_layers, uses_gradients=False, **kwargs)
        self.top_k = top_k

    def _get_confusing_classes(self, logits, target_idx):
        """Helper to get the top-k confusing classes for a given target category."""
        topk = torch.topk(logits, self.top_k + 1).indices
        # Remove the target class from the list of confusing classes
        topk = [i.item() for i in topk if i.item() != target_idx]
        return topk[:self.top_k]

    def _compute_cam_from_gradient(self, G_contrast, A):
        """
        Computes the CAM given the contrastive gradient and activations.
        This follows steps 4-9 of the mathematical specification.
        """
        # Step 4: Reshape G_contrast so spatial dimensions are flattened.
        # Original shape: (C, H, W), Target shape: ((H*W), C)
        C, H, W = G_contrast.shape
        G_tilde_contrast = G_contrast.view(C, H * W).t()

        # Step 5: Compute its Singular Value Decomposition.
        # We add a small epsilon for numerical stability.
        _, _, Vt = torch.linalg.svd(G_tilde_contrast + 1e-8)

        # Step 6: Take the first right singular vector.
        v1 = Vt[0, :]  # Shape: (C)

        # Step 7: Define per-channel weights.
        alpha = v1 # Shape: (C)

        # Step 8: Build the CAM.
        # A has shape (C, H, W). We perform a weighted sum over the channels.
        cam = torch.einsum('c,chw->hw', alpha, A)

        # Step 9: Apply ReLU and normalize.
        cam = F.relu(cam)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-12)
        return cam

    def forward(self, input_tensor, targets, eigen_smooth=False):
        # Move the input tensor to the model's device.
        input_tensor = input_tensor.to(self.device)

        # Manually capture activations and model outputs (logits)
        # We need to do this manually because we need gradients w.r.t. activations,
        # which requires setting retain_grad=True on the activation tensor.
        activations = {}
        handles = []
        for layer in self.target_layers:
            def hook(module, input, output):
                # Detach and clone to avoid in-place modification issues
                activations[layer] = output
                output.retain_grad()
            handles.append(layer.register_forward_hook(hook))

        outputs = self.model(input_tensor)

        # Clean up hooks
        for handle in handles:
            handle.remove()

        if targets is None:
            target_categories = np.argmax(outputs.cpu().data.numpy(), axis=-1)
            targets = [ClassifierOutputTarget(category) for category in target_categories]

        batch_size = input_tensor.size(0)
        cam_per_layer = []

        # Process each target layer
        for target_layer in self.target_layers:
            A_batch = activations[target_layer]
            cam_batch = []

            # Process each image in the batch
            for i in range(batch_size):
                target = targets[i]
                A = A_batch[i] # Activation for the i-th image, Shape: (C, H, W)

                # Step 1: Compute the target gradient (G+)
                target_score = target(outputs[i].unsqueeze(0))
                self.model.zero_grad()
                target_grad, = torch.autograd.grad(target_score, A, retain_graph=True, allow_unused=True)
                if target_grad is None: target_grad = torch.zeros_like(A)

                # Step 2: Compute the average gradient for the top-K confusing classes (G-)
                confusing_classes = self._get_confusing_classes(outputs[i], target.category)
                avg_confusing_grad = torch.zeros_like(A)
                if len(confusing_classes) > 0:
                    for c_idx in confusing_classes:
                        confusing_target = ClassifierOutputTarget(c_idx)
                        confusing_score = confusing_target(outputs[i].unsqueeze(0))
                        self.model.zero_grad()
                        confusing_grad, = torch.autograd.grad(confusing_score, A, retain_graph=True, allow_unused=True)
                        if confusing_grad is not None:
                            avg_confusing_grad += confusing_grad
                    avg_confusing_grad /= len(confusing_classes)

                # Step 3: Form the contrastive gradient
                G_contrast = target_grad - avg_confusing_grad

                # Compute the CAM for the current image
                cam = self._compute_cam_from_gradient(G_contrast, A)
                cam_batch.append(cam.unsqueeze(0))

            # Step 10: Upscale CAM to the input size
            cam_batch_tensor = torch.cat(cam_batch, dim=0)
            target_size = self.get_target_width_height(input_tensor)
            scaled_cams = scale_cam_image(cam_batch_tensor.unsqueeze(1).detach().cpu().numpy(), target_size)
            cam_per_layer.append(scaled_cams)

        return self.aggregate_multi_layers(cam_per_layer)

if __name__ == '__main__':
    import torch.nn as nn
    import matplotlib.pyplot as plt

    # Dummy CNN and random input
    class DummyCNN(nn.Module):
        def __init__(self):
            super(DummyCNN, self).__init__()
            self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
            self.relu1 = nn.ReLU()
            self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
            self.relu2 = nn.ReLU()
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(32, 10)

        def forward(self, x):
            x = self.relu1(self.conv1(x))
            x = self.relu2(self.conv2(x))
            x = self.pool(x)
            x = x.view(x.size(0), -1)
            x = self.fc(x)
            return x

    model = DummyCNN()
    target_layers = [model.conv2]

    # Random input tensor
    input_tensor = torch.randn(1, 3, 32, 32)

    # Initialize ContrastiveSVD_CAM
    cam = ContrastiveSVD_CAM(model=model, target_layers=target_layers)

    # Set the target category
    targets = [ClassifierOutputTarget(2)]

    # Generate the CAM
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)

    # Verify tensor shapes and visualize the result
    print("CAM shape:", grayscale_cam.shape)

    # The output should be a numpy array, so we use matplotlib to show it
    plt.imshow(grayscale_cam[0, :], cmap='hot')
    plt.title("ContrastiveSVD_CAM")
    plt.show()
