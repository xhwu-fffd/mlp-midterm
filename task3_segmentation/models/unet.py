"""U-Net implemented from scratch with the standard 4-down/4-up topology.

Notes vs. the original 2015 paper (intentional, modern adjustments):
  * BatchNorm after each Conv — substantially speeds up convergence from random init.
  * padding=1 in DoubleConv (paper uses unpadded conv → output smaller than input);
    with padding we can `cat` skip features without center-cropping.
  * `up_mode='transpose'` uses ConvTranspose2d for learnable upsampling (paper);
    `'bilinear'` uses bilinear+1x1 conv (smaller, often sufficient).

NO PRETRAINED WEIGHTS are loaded anywhere in this file (per task requirement).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Conv3x3 + (BN +) ReLU  ×2"""

    def __init__(self, in_ch: int, out_ch: int, use_bn: bool = True) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=not use_bn),
        ]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=not use_bn))
        if use_bn:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    """MaxPool 2× → DoubleConv"""

    def __init__(self, in_ch: int, out_ch: int, use_bn: bool = True) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch, use_bn=use_bn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class Up(nn.Module):
    """Upsample 2× → cat with skip → DoubleConv"""

    def __init__(self, in_ch: int, out_ch: int, use_bn: bool = True,
                 mode: str = "transpose") -> None:
        super().__init__()
        if mode == "transpose":
            self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
            cat_ch = in_ch  # (in_ch // 2) + (in_ch // 2 from skip)
        elif mode == "bilinear":
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(in_ch, in_ch // 2, kernel_size=1, bias=False),
            )
            cat_ch = in_ch
        else:
            raise ValueError(f"Unknown up mode: {mode}")
        self.conv = DoubleConv(cat_ch, out_ch, use_bn=use_bn)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # If shapes are off by 1 px (odd input), pad x to match skip
        if x.shape[-2:] != skip.shape[-2:]:
            dh = skip.size(-2) - x.size(-2)
            dw = skip.size(-1) - x.size(-1)
            x = F.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """U-Net with configurable base channel count.

    Default base_channels=64 → channels: 64,128,256,512,1024 (~31M params).
    """

    def __init__(self, num_classes: int, in_channels: int = 3,
                 base_channels: int = 64, use_bn: bool = True,
                 up_mode: str = "transpose") -> None:
        super().__init__()
        c = base_channels
        # Encoder
        self.in_conv = DoubleConv(in_channels, c, use_bn=use_bn)
        self.down1 = Down(c, c * 2, use_bn=use_bn)
        self.down2 = Down(c * 2, c * 4, use_bn=use_bn)
        self.down3 = Down(c * 4, c * 8, use_bn=use_bn)
        # Bottleneck
        self.down4 = Down(c * 8, c * 16, use_bn=use_bn)
        # Decoder
        self.up1 = Up(c * 16, c * 8, use_bn=use_bn, mode=up_mode)
        self.up2 = Up(c * 8, c * 4, use_bn=use_bn, mode=up_mode)
        self.up3 = Up(c * 4, c * 2, use_bn=use_bn, mode=up_mode)
        self.up4 = Up(c * 2, c, use_bn=use_bn, mode=up_mode)
        # Head
        self.head = nn.Conv2d(c, num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.in_conv(x)        # H, W
        x2 = self.down1(x1)         # H/2
        x3 = self.down2(x2)         # H/4
        x4 = self.down3(x3)         # H/8
        x5 = self.down4(x4)         # H/16  (bottleneck)
        x = self.up1(x5, x4)        # H/8
        x = self.up2(x, x3)         # H/4
        x = self.up3(x, x2)         # H/2
        x = self.up4(x, x1)         # H
        return self.head(x)         # (B, C, H, W) logits
