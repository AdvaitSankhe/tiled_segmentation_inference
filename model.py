"""U-Net with optional FPN fusion. Returns per-pixel embeddings and seed logits."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, padding_mode="reflect", bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, padding_mode="reflect", bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, in_channels, base_filters=24, dropout=0.0):
        super().__init__()
        f = base_filters
        self.enc1 = ConvBlock(in_channels, f, dropout)
        self.enc2 = ConvBlock(f, f * 2, dropout)
        self.enc3 = ConvBlock(f * 2, f * 4, dropout)
        self.enc4 = ConvBlock(f * 4, f * 8, dropout)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(f * 8, f * 16, dropout)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        return b, [e1, e2, e3, e4]


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, dropout=0.0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        self.conv = ConvBlock(in_ch // 2 + skip_ch, out_ch, dropout)

    def forward(self, x, skip):
        x = self.up(x)
        return self.conv(torch.cat([x, skip], dim=1))


class Decoder(nn.Module):
    def __init__(self, base_filters=24, dropout=0.0):
        super().__init__()
        f = base_filters
        self.dec4 = DecoderBlock(f * 16, f * 8, f * 8, dropout)
        self.dec3 = DecoderBlock(f * 8, f * 4, f * 4, dropout)
        self.dec2 = DecoderBlock(f * 4, f * 2, f * 2, dropout)
        self.dec1 = DecoderBlock(f * 2, f, f, dropout)

    def forward(self, bottleneck, skips):
        e1, e2, e3, e4 = skips
        d4 = self.dec4(bottleneck, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        return d1, [d2, d3, d4]


class FPNFusion(nn.Module):
    def __init__(self, base_filters):
        super().__init__()
        f = base_filters
        self.lat1 = nn.Conv2d(f, f, 1)
        self.lat2 = nn.Conv2d(f * 2, f, 1)
        self.lat3 = nn.Conv2d(f * 4, f, 1)
        self.lat4 = nn.Conv2d(f * 8, f, 1)
        self.smooth = nn.Sequential(
            nn.Conv2d(f, f, 3, padding=1, padding_mode="reflect", bias=False),
            nn.BatchNorm2d(f),
            nn.ReLU(inplace=True),
        )

    def forward(self, d1, levels):
        d2, d3, d4 = levels
        p4 = self.lat4(d4)
        p3 = self.lat3(d3) + F.interpolate(p4, size=d3.shape[2:], mode="bilinear", align_corners=False)
        p2 = self.lat2(d2) + F.interpolate(p3, size=d2.shape[2:], mode="bilinear", align_corners=False)
        p1 = self.lat1(d1) + F.interpolate(p2, size=d1.shape[2:], mode="bilinear", align_corners=False)
        return self.smooth(p1)


class StandSegModel(nn.Module):
    def __init__(self, in_channels, embedding_dim=16, base_filters=24, dropout=0.2, use_fpn=False):
        super().__init__()
        f = base_filters
        self.encoder = Encoder(in_channels, base_filters=f, dropout=dropout)
        self.decoder = Decoder(base_filters=f, dropout=dropout)
        self.use_fpn = use_fpn
        if use_fpn:
            self.fpn = FPNFusion(base_filters=f)
        self.embedding_head = nn.Conv2d(f, embedding_dim, 1)
        self.seed_head = nn.Conv2d(f, 1, 1)

    def forward(self, x):
        bottleneck, skips = self.encoder(x)
        d1, decoder_levels = self.decoder(bottleneck, skips)
        shared = self.fpn(d1, decoder_levels) if self.use_fpn else d1
        embedding = F.normalize(self.embedding_head(shared), p=2, dim=1)
        seed = self.seed_head(shared)
        return {"embedding": embedding, "seed": seed}
