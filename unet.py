"""From-scratch UNet (oldingi dars mashqlari, i - viii)."""
import torch
from torch import nn


class UNetBlock(nn.Module):
    def __init__(self, in_chs, out_chs, ks=3, p=1, act_func="ReLU", dropout_rate=0.3):
        super().__init__()
        # v: aktivatsiya funksiyasini tanlash
        acts = {"ReLU": nn.ReLU(inplace=True), "LeakyReLU": nn.LeakyReLU(0.1), "ELU": nn.ELU()}
        activation = acts.get(act_func, nn.ReLU(inplace=True))

        # i, iii, iv: bitta conv, o'zgaruvchan kernel va Dropout
        self.block = nn.Sequential(
            nn.Conv2d(in_chs, out_chs, kernel_size=ks, padding=p),
            nn.BatchNorm2d(out_chs),
            activation,
            nn.Dropout2d(p=dropout_rate),
        )

    def forward(self, x):
        return self.block(x)


class DownSampling(nn.Module):
    def __init__(self, in_chs, out_chs, ks=3, p=1, act_func="ReLU", dropout_rate=0.3):
        super().__init__()
        # ii: AvgPool2d ishlatish
        self.down = nn.Sequential(
            nn.AvgPool2d(kernel_size=2, stride=2),
            UNetBlock(in_chs, out_chs, ks=ks, p=p, act_func=act_func, dropout_rate=dropout_rate),
        )

    def forward(self, x):
        return self.down(x)


class UpSampling(nn.Module):
    def __init__(self, in_chs, out_chs, mode="bilinear", act_func="ReLU", dropout_rate=0.3):
        super().__init__()
        # 3 xil upsample mode: bilinear, nearest, tr_conv
        if mode == "tr_conv":
            self.up = nn.ConvTranspose2d(in_chs, in_chs // 2, kernel_size=2, stride=2)
        else:
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode=mode),
                nn.Conv2d(in_chs, in_chs // 2, kernel_size=1),  # kanallarni moslash
            )
        # skip connectiondan keyin: in_chs // 2 (upsampled) + in_chs // 2 (skip) = in_chs
        self.conv = UNetBlock(in_chs, out_chs, act_func=act_func, dropout_rate=dropout_rate)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY, diffX = x2.size()[2] - x1.size()[2], x2.size()[3] - x1.size()[3]
        x1 = torch.nn.functional.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class FinalConv(nn.Module):
    def __init__(self, in_chs, out_chs, apply_softmax=False):
        super().__init__()
        # vi: ixtiyoriy Softmax
        self.apply_softmax = apply_softmax
        self.conv = nn.Conv2d(in_chs, out_chs, kernel_size=1)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        out = self.conv(x)
        return self.softmax(out) if self.apply_softmax else out


class UNet(nn.Module):
    def __init__(self, in_chs, ch_list=(64, 128, 256, 512), n_cls=2, up_method="tr_conv",
                 act_func="ReLU", dropout_rate=0.1):
        super().__init__()
        # viii: for loop va ch_list
        self.init_conv = UNetBlock(in_chs, ch_list[0], act_func=act_func, dropout_rate=dropout_rate)

        self.encoders = nn.ModuleList()
        for i in range(len(ch_list) - 1):
            ks = 3 if i == 0 else 5  # iii: turli kernel
            self.encoders.append(DownSampling(ch_list[i], ch_list[i + 1], ks=ks, p=ks // 2,
                                              act_func=act_func, dropout_rate=dropout_rate))

        self.decoders = nn.ModuleList()
        reversed_chs = list(reversed(ch_list))
        for i in range(len(reversed_chs) - 1):
            self.decoders.append(UpSampling(reversed_chs[i], reversed_chs[i + 1], mode=up_method,
                                            act_func=act_func, dropout_rate=dropout_rate))

        # apply_softmax=False: nn.CrossEntropyLoss softmax'ni o'zi ichida hisoblaydi va
        # "logits" kutadi. Bu yerda ham softmax qilinsa, u ikki marta ishlaydi va
        # gradientlar kichrayib, model sekin o'rganadi.
        self.classifier = FinalConv(ch_list[0], n_cls, apply_softmax=False)

    def forward(self, x):
        features = [self.init_conv(x)]
        for enc in self.encoders:
            features.append(enc(features[-1]))

        up_in = features.pop()
        for dec in self.decoders:
            skip_conn = features.pop()
            up_in = dec(up_in, skip_conn)

        return self.classifier(up_in)


if __name__ == "__main__":
    m = UNet(in_chs=3, n_cls=2)
    print(m(torch.rand(2, 3, 224, 224)).shape)  # [2, 2, 224, 224] bo'lishi kerak
