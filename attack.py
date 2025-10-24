import copy
import random

import torch.nn.functional as F
from torchvision import models

from utils import *


class FDMPA(object):
    """
    This attack combines frequency domain transformations with model perturbation techniques.
    """

    def __init__(self, model_name, epsilon=16 / 255, targeted=False, random_start=False, norm='linfty',
                 loss='crossentropy', device=None):
        """
        Initialize the FDMPA attack with hyperparameters.

        Args:
            model_name (str/list): Name(s) of surrogate model(s)
            epsilon (float): Perturbation budget
            targeted (bool): Targeted or untargeted attack
            random_start (bool): Whether to initialize perturbation randomly
            norm (str): Norm constraint ('linfty' or 'l2')
            loss (str): Loss function type
            device (torch.device): Device to run the attack
        """
        # Set random seeds for reproducibility
        random.seed(1000)
        np.random.seed(1000)
        torch.manual_seed(1000)
        torch.cuda.manual_seed_all(1000)
        torch.backends.cudnn.deterministic = True

        # Attack hyperparameters
        self.epoch = 10
        self.decay = 1.
        self.alpha = 1.6 / 255
        self.num_spectrum = 20
        self.low_freq = None
        self.mid_freq = None
        self.high_freq = None
        self.patch_size = 8
        self.mask_prob = 0.2
        self.mix_strength = 0.3
        self.filter_ratio = 0.2
        self.layer_ratio = 1
        self.scale_range = (0.9, 1.0)

        # Initialize model and attack parameters
        self.model = self.load_model(model_name)
        self.model_copy_ori = copy.deepcopy(self.model)
        self.epsilon = epsilon
        self.targeted = targeted
        self.random_start = random_start
        self.norm = norm
        self.loss = loss

        # Set device
        if isinstance(self.model, EnsembleModel):
            self.device = self.model.device
        else:
            self.device = next(self.model.parameters()).device if device is None else device

        self.loss = self.loss_function(loss)

    # ====================== Core Attack Methods ======================
    def forward(self, data, label, **kwargs):
        """
        Main attack procedure generating adversarial perturbations.

        Args:
            data: (N, C, H, W) tensor for input images
            label: (N,) tensor for ground-truth labels if untargeted,
                   or targeted labels if targeted attack

        Returns:
            delta: Adversarial perturbation tensor
        """
        if self.targeted:
            assert len(label) == 2
            label = label[1]  # the second element is the targeted label tensor

        data = data.clone().detach().to(self.device)
        label = label.clone().detach().to(self.device)

        # Initialize adversarial perturbation
        delta = self.init_delta(data)
        momentum = 0
        self.low_freq, self.mid_freq, self.high_freq = self.get_freq_masks(data)

        for _ in range(self.epoch):
            self.model = self.model_perturbation(self.layer_ratio,
                                                 self.filter_ratio,
                                                 self.scale_range).eval()

            grads = 0
            for _ in range(self.num_spectrum):
                # Obtain transformed data
                x_idct = self.transform(data + delta)

                # Calculate loss and gradients
                logits = self.get_logits(x_idct)
                loss = self.get_loss(logits, label)
                grad = self.get_grad(loss, x_idct)
                grads += grad

            grads /= self.num_spectrum

            # Update momentum and perturbation
            momentum = self.get_momentum(grads, momentum)
            delta = self.update_delta(delta, data, momentum, self.alpha)

        return delta.detach()

    def __call__(self, *input, **kwargs):
        """Wrapper for forward method."""
        self.model.eval()
        return self.forward(*input, **kwargs)

    # ====================== Model Manipulation Methods ======================
    def load_model(self, model_name):
        """
        Load surrogate model(s) from torchvision or timm.

        Args:
            model_name (str/list): Model name(s) to load

        Returns:
            Wrapped model(s) ready for attack
        """

        def load_single_model(model_name):
            if model_name in timm.list_models():
                print('=> Loading model {} from timm.models'.format(model_name))
                model = timm.create_model(model_name, pretrained=True)
            elif model_name in models.__dict__.keys():
                print('=> Loading model {} from torchvision.models'.format(model_name))
                model = models.__dict__[model_name](weights="DEFAULT")
            else:
                raise ValueError('Model {} not supported'.format(model_name))
            return wrap_model(model.eval().cuda())

        if isinstance(model_name, list):
            return EnsembleModel([load_single_model(name) for name in model_name])
        else:
            return load_single_model(model_name)

    def model_perturbation(self, layer_ratio, filter_ratio, scale_range, select_from_end=True):
        """
        Perturb model weights by scaling selected filters.

        Args:
            layer_ratio: Ratio of layers to perturb
            filter_ratio: Ratio of filters to scale in selected layers
            scale_range: Tuple for scaling range
            select_from_end: Whether to select layers from end

        Returns:
            Perturbed model copy
        """
        assert 0 <= layer_ratio <= 1, "layer_ratio must be between 0 and 1"
        assert 0 <= filter_ratio <= 1, "filter_ratio must be between 0 and 1"
        assert len(scale_range) == 2 and scale_range[0] <= scale_range[1], "Invalid scale_range"

        if layer_ratio == 0:
            return copy.deepcopy(self.model_copy_ori)

        model_copy = copy.deepcopy(self.model_copy_ori)
        conv_layers = [m for m in model_copy.modules() if isinstance(m, nn.Conv2d)]
        num_layers = len(conv_layers)
        num_to_modify = max(1, int(num_layers * layer_ratio))

        # Select layers to modify
        if select_from_end:
            selected_layers = conv_layers[-num_to_modify:]
        else:
            selected_layers = random.sample(conv_layers, num_to_modify)

        # Apply scaling to selected filters
        for module in selected_layers:
            weight = module.weight.data
            out_channels = weight.size(0)
            num_to_scale = max(1, int(out_channels * filter_ratio))
            selected = torch.randperm(out_channels)[:num_to_scale]

            scales = torch.FloatTensor(num_to_scale, 1, 1, 1).to(weight.device)
            scales.uniform_(*scale_range)

            with torch.no_grad():
                weight[selected] *= scales

        return model_copy

    # ====================== Frequency Domain Methods ======================
    def get_freq_masks(self, x):
        """
        Generate frequency masks for low, mid and high frequencies.

        Args:
            x: Input tensor

        Returns:
            Tuple of (low_freq_mask, mid_freq_mask, high_freq_mask)
        """
        low_h_ratio = 0.04
        low_w_ratio = 0.04
        high_h_ratio = 0.36
        high_w_ratio = 0.36

        h, w = x.shape[2], x.shape[3]

        hl = int(h * low_h_ratio)
        wl = int(w * low_w_ratio)
        hh = int(h * high_h_ratio)
        wh = int(w * high_w_ratio)

        low_freq = torch.zeros_like(x).cuda()
        low_freq[:, :, :hl, :wl] = 1.0
        high_freq = torch.zeros_like(x).cuda()
        high_freq[:, :, -hh:, -wh:] = 1.0
        mid_freq = 1.0 - low_freq - high_freq

        return low_freq, mid_freq, high_freq

    def transform(self, x, **kwargs):
        """
        Apply frequency domain transformation to input.

        Args:
            x: Input tensor

        Returns:
            Transformed tensor
        """
        noise = (torch.randn_like(x) * self.epsilon).to(self.device)
        x_dct = self.dct_2d(x + noise)

        # Mix with shuffled version
        shuffled = x_dct[torch.randperm(x_dct.size(0))].detach()
        mixed = self.mid_freq * ((1 - self.mix_strength) * x_dct + self.mix_strength * shuffled)

        # Apply masking
        masked = (self.low_freq + self.high_freq) * self.block_mask(x_dct, self.patch_size, self.mask_prob)

        return self.idct_2d(mixed + masked)

    def block_mask(self, x, patch_size, mask_prob):
        """
        Apply block-wise random masking.

        Args:
            x: Input tensor
            patch_size: Size of patches to mask
            mask_prob: Probability of masking a patch

        Returns:
            Masked tensor
        """
        batch_size, channels, height, width = x.size()
        h_blocks = height // patch_size
        w_blocks = width // patch_size

        mask = torch.rand(batch_size, channels, h_blocks, w_blocks, device=x.device) < mask_prob
        mask = F.interpolate(mask.float(), size=(height, width), mode='nearest')

        return x * (1 - mask)

    # ====================== DCT/IDCT Methods ======================
    def dct(self, x, norm=None):
        """
        1D Discrete Cosine Transform, Type II.
        (Adapted from https://github.com/yuyang-long/SSA/blob/master/dct.py)

        Args:
            x: Input signal
            norm: Normalization mode ('ortho' or None)

        Returns:
            DCT-II transformed signal
        """
        x_shape = x.shape
        N = x_shape[-1]
        x = x.contiguous().view(-1, N)

        v = torch.cat([x[:, ::2], x[:, 1::2].flip([1])], dim=1)
        Vc = torch.fft.fft(v)

        k = - torch.arange(N, dtype=x.dtype, device=x.device)[None, :] * np.pi / (2 * N)
        W_r = torch.cos(k)
        W_i = torch.sin(k)

        V = Vc.real * W_r - Vc.imag * W_i
        if norm == 'ortho':
            V[:, 0] /= np.sqrt(N) * 2
            V[:, 1:] /= np.sqrt(N / 2) * 2

        V = 2 * V.view(*x_shape)
        return V

    def idct(self, X, norm=None):
        """
        Inverse DCT-II (Type III).
        (Adapted from https://github.com/yuyang-long/SSA/blob/master/dct.py)

        Args:
            X: Input signal
            norm: Normalization mode ('ortho' or None)

        Returns:
            Original signal before DCT-II
        """
        x_shape = X.shape
        N = x_shape[-1]
        X_v = X.contiguous().view(-1, x_shape[-1]) / 2

        if norm == 'ortho':
            X_v[:, 0] *= np.sqrt(N) * 2
            X_v[:, 1:] *= np.sqrt(N / 2) * 2

        k = torch.arange(x_shape[-1], dtype=X.dtype, device=X.device)[None, :] * np.pi / (2 * N)
        W_r = torch.cos(k)
        W_i = torch.sin(k)

        V_t_r = X_v
        V_t_i = torch.cat([X_v[:, :1] * 0, -X_v.flip([1])[:, :-1]], dim=1)

        V_r = V_t_r * W_r - V_t_i * W_i
        V_i = V_t_r * W_i + V_t_i * W_r

        V = torch.cat([V_r.unsqueeze(2), V_i.unsqueeze(2)], dim=2)
        tmp = torch.complex(real=V[:, :, 0], imag=V[:, :, 1])
        v = torch.fft.ifft(tmp)

        x = v.new_zeros(v.shape)
        x[:, ::2] += v[:, :N - (N // 2)]
        x[:, 1::2] += v.flip([1])[:, :N // 2]

        return x.view(*x_shape).real

    def dct_2d(self, x, norm=None):
        """
        2D Discrete Cosine Transform.

        Args:
            x: Input signal
            norm: Normalization mode

        Returns:
            2D transformed signal
        """
        X1 = self.dct(x, norm=norm)
        X2 = self.dct(X1.transpose(-1, -2), norm=norm)
        return X2.transpose(-1, -2)

    def idct_2d(self, X, norm=None):
        """
        2D Inverse Discrete Cosine Transform.

        Args:
            X: Input signal
            norm: Normalization mode

        Returns:
            Original 2D signal before DCT
        """
        x1 = self.idct(X, norm=norm)
        x2 = self.idct(x1.transpose(-1, -2), norm=norm)
        return x2.transpose(-1, -2)

    # ====================== Helper Methods ======================
    def get_logits(self, x, **kwargs):
        """Get model predictions for input."""
        return self.model(x)

    def get_loss(self, logits, label):
        """Calculate attack loss."""
        return -self.loss(logits, label) if self.targeted else self.loss(logits, label)

    def get_grad(self, loss, delta, **kwargs):
        """Compute gradients for attack."""
        return torch.autograd.grad(loss, delta, retain_graph=False, create_graph=False)[0]

    def get_momentum(self, grad, momentum, **kwargs):
        """Calculate momentum term."""
        return momentum * self.decay + grad / (grad.abs().mean(dim=(1, 2, 3), keepdim=True))

    def init_delta(self, data, **kwargs):
        """Initialize perturbation tensor."""
        delta = torch.zeros_like(data).to(self.device)
        if self.random_start:
            if self.norm == 'linfty':
                delta.uniform_(-self.epsilon, self.epsilon)
            else:
                delta.normal_(-self.epsilon, self.epsilon)
                d_flat = delta.view(delta.size(0), -1)
                n = d_flat.norm(p=2, dim=-1).view(delta.size(0), 1, 1, 1)
                r = torch.zeros_like(data).uniform_(0, 1).to(self.device)
                delta *= r / n * self.epsilon
            delta = clamp(delta, img_min - data, img_max - data)
        delta.requires_grad = True
        return delta

    def update_delta(self, delta, data, grad, alpha, **kwargs):
        """Update perturbation tensor with gradient."""
        if self.norm == 'linfty':
            delta = torch.clamp(delta + alpha * grad.sign(), -self.epsilon, self.epsilon)
        else:
            grad_norm = torch.norm(grad.view(grad.size(0), -1), dim=1).view(-1, 1, 1, 1)
            scaled_grad = grad / (grad_norm + 1e-20)
            delta = (delta + scaled_grad * alpha).view(delta.size(0), -1).renorm(p=2, dim=0,
                                                                                 maxnorm=self.epsilon).view_as(delta)
        delta = clamp(delta, img_min - data, img_max - data)
        return delta.detach().requires_grad_(True)

    def loss_function(self, loss):
        """Get loss function for attack."""
        if loss == 'crossentropy':
            return nn.CrossEntropyLoss()
        else:
            raise Exception("Unsupported loss {}".format(loss))
