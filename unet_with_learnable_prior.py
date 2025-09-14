import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

class UnetWithLearnablePrior(nn.Module):
    def __init__(self, encoder_name="resnet34", encoder_weights="imagenet",
                 in_channels=3, classes=1, image_size=384, init_prior=None, prior_weight=1.0):
        super().__init__()
        self.unet = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels + 1,
            classes=classes,
        )
        self.prior_weight = prior_weight
        self.image_mean = 0.5
        self.image_std = 0.5
        self.prior_logits = nn.Parameter(torch.randn(1, 1, image_size, image_size) * 0.01)
        if init_prior is not None:
            #p = torch.tensor((init_prior+0.15)*0.6, dtype=torch.float32).clamp(1e-6, 1 - 1e-6)
            p = torch.tensor((init_prior), dtype=torch.float32).clamp(1e-6, 1 - 1e-6)
            #p = torch.tensor((init_prior*0.351)-0.057, dtype=torch.float32).clamp(1e-6, 1 - 1e-6)
            logits = torch.log(p / (1.0 - p))
            with torch.no_grad():
                self.prior_logits.data = logits.unsqueeze(0).unsqueeze(0)

    @property
    def learnable_prior(self):
        return torch.sigmoid(self.prior_logits)
    
    def peek_prior(self):
        return self.prior_logits.detach().cpu().numpy()

    def _get_normalized_prior(self, device, batch_size):
        prior = self.learnable_prior
        prior = (prior - self.image_mean)*self.prior_weight / self.image_std 
        prior = prior.to(device).expand(batch_size, -1, -1, -1)
        return prior

    def forward(self, x):
        prior = self._get_normalized_prior(x.device, x.shape[0])
        inp = torch.cat([x, prior], dim=1)
        return self.unet(inp)
    

    def forward_with_prior(self, x, prior):
        prior = (prior - self.image_mean)*self.prior_weight / self.image_std
        prior = prior.to(x.device).expand(x.shape[0], -1, -1, -1)
        inp = torch.cat([x, prior], dim=1)
        return self.unet(inp)


if __name__ == "__main__":
    ''' Lets set an example prior and plot it after passing it through the sigmoid activation in learnable_prior.
    Set a seed for reproducibility.'''
    print("Testing UnetWithLearnablePrior with an example prior")
    import numpy as np
    
    temp = np.zeros((384, 384), dtype=np.float32)
    for row_id in range(384):
        if row_id > 128:
            temp[row_id, :] = (row_id/384) 
    mean = temp.mean()
    std = temp.std()
    print(f"Initial Prior mean: {0.5-mean}, std: {std}")

    model = UnetWithLearnablePrior(init_prior=temp, prior_weight=1.0)
    
    parse_prior = model.peek_prior()[0, 0]
    print(f"Initial Prior min: {temp.min()}, max: {temp.max()}")
    pmin = parse_prior.min()
    pmax = parse_prior.max()
    parse_prior_sigmoid = model.learnable_prior.detach().cpu().numpy()[0, 0]
    print(f"Learned Prior min: {pmin}, max: {pmax}")
    import matplotlib.pyplot as plt
    fig, (ax,bx,cx) = plt.subplots(1,3)
    this_cmap = 'rainbow'
    im1 = ax.imshow(temp, cmap=this_cmap, vmin=pmin, vmax=pmax)
    im2 = bx.imshow(parse_prior, cmap=this_cmap, vmin=pmin, vmax=pmax)
    cx.imshow(parse_prior_sigmoid-temp, cmap=this_cmap, vmin=pmin, vmax=pmax)
    ax.set_title("Initial Prior")
    bx.set_title("Logits")
    cx.set_title("Sigmoid of Logits")
    ax.set_axis_off()
    bx.set_axis_off()
    cx.set_axis_off()
    fig.colorbar(im2, ax=[ax, bx, cx], orientation='vertical', fraction=0.046, pad=0.04)
    plt.show()