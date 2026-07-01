import torch
import torch.nn as nn
import torch.nn.functional as F

class SeparableConv2d(nn.Module):
    def __init__(self, cin, cout, k=3, stride=1, padding=1):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, k, stride, padding, groups=cin, bias=False)
        self.pw = nn.Conv2d(cin, cout, 1, 1, 0, bias=False)

    def forward(self, x):
        return self.pw(self.dw(x))


class EntryBlock(nn.Module):
    def __init__(self, cin, cout, first_relu=True):
        super().__init__()
        self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, 2, bias=False),
                                  nn.BatchNorm2d(cout))
        layers = []
        if first_relu:
            layers.append(nn.ReLU(inplace=True))
        layers += [SeparableConv2d(cin, cout), nn.BatchNorm2d(cout),
                   nn.ReLU(inplace=True),
                   SeparableConv2d(cout, cout), nn.BatchNorm2d(cout),
                   nn.MaxPool2d(3, 2, 1)]
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return self.body(x) + self.skip(x)


class ScratchEntryFlow(nn.Module):
    def __init__(self, out_ch=728):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, bias=False), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 64, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(True))
        self.b1 = EntryBlock(64, 128, first_relu=False)
        self.b2 = EntryBlock(128, 256)
        self.b3 = EntryBlock(256, out_ch)

    def forward(self, x):
        return self.b3(self.b2(self.b1(self.stem(x))))


def build_feature_extractor(pretrained=True, out_ch=728):
  
    try:
        import timm
        m = timm.create_model("xception", pretrained=pretrained)
    
        seq, hit = [], False
        for name, mod in m.named_children():
            seq.append(mod)
            if name == "block3":
                hit = True
                break
        if not hit:
            raise RuntimeError("timm xception layout changed")
        net = nn.Sequential(*seq)
        with torch.no_grad():
            o = net(torch.zeros(1, 3, 300, 300))
        assert o.shape[1] == out_ch and o.shape[2] == 19, f"got {tuple(o.shape)}"
        print(f"[model] using timm Xception entry flow (pretrained={pretrained})")
        return net
    except Exception as e:
        print(f"[model] timm unavailable/mismatch ({e}); using scratch entry flow")
        return ScratchEntryFlow(out_ch)


class TokenEmbedding(nn.Module):
    def __init__(self, T, HW, C):
        super().__init__()
        self.spatial_cls = nn.Parameter(torch.zeros(1, 1, 1, C))
        self.temporal_cls = nn.Parameter(torch.zeros(1, 1, HW + 1, C))
        self.pos = nn.Parameter(torch.zeros(1, T + 1, HW + 1, C))
        for p in (self.spatial_cls, self.temporal_cls, self.pos):
            nn.init.trunc_normal_(p, std=0.02)

    def forward(self, feat):                     
        B, T, C, H, W = feat.shape
        tok = feat.flatten(3).permute(0, 1, 3, 2)        
        tok = torch.cat([self.spatial_cls.expand(B, T, 1, C), tok], dim=2)
        tok = torch.cat([self.temporal_cls.expand(B, 1, -1, C), tok], dim=1)
        return tok + self.pos                            


def self_subtract(I):                              
    head = I[:, 0:2]                              
    resid = I[:, 2:] - I[:, 1:-1]                  
    return torch.cat([head, resid], dim=1)


class MHA(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        assert dim % heads == 0
        self.h, self.d = heads, dim // heads
        self.scale = self.d ** -0.5
        self.q = nn.Linear(dim, dim); self.k = nn.Linear(dim, dim); self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)
        self.last_attn = None; self.last_grad = None

    def _hook(self, g): self.last_grad = g

    def forward(self, qk, v, save=False):        
        Bx, L, C = qk.shape
        q = self.q(qk).view(Bx, L, self.h, self.d).transpose(1, 2)
        k = self.k(qk).view(Bx, L, self.h, self.d).transpose(1, 2)
        val = self.v(v).view(Bx, L, self.h, self.d).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(-1)
        if save:
            self.last_attn = attn
            if attn.requires_grad:
                attn.retain_grad(); attn.register_hook(self._hook)
        out = (attn @ val).transpose(1, 2).reshape(Bx, L, C)
        return self.proj(out)


class TemporalAttention(nn.Module):               
    def __init__(self, dim, heads):
        super().__init__(); self.mha = MHA(dim, heads)

    def forward(self, x, x_sub, save=False):      
        B, P, S, C = x.shape
        v = x.permute(0, 2, 1, 3).reshape(B * S, P, C)
        qk = x_sub.permute(0, 2, 1, 3).reshape(B * S, P, C)
        o = self.mha(qk, v, save)
        return o.reshape(B, S, P, C).permute(0, 2, 1, 3)


class SpatialAttention(nn.Module):              
    def __init__(self, dim, heads):
        super().__init__(); self.mha = MHA(dim, heads)

    def forward(self, x, save=False):            
        B, P, S, C = x.shape
        z = x.reshape(B * P, S, C)
        o = self.mha(z, z, save)
        return o.reshape(B, P, S, C)


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0, use_ss=True):
        super().__init__()
        self.use_ss = use_ss
        self.nt = nn.LayerNorm(dim); self.temporal = TemporalAttention(dim, heads)
        self.ns = nn.LayerNorm(dim); self.spatial = SpatialAttention(dim, heads)
        self.nf = nn.LayerNorm(dim)
        h = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim))

    def forward(self, x, save=False):
        xn = self.nt(x)
        xs = self_subtract(xn) if self.use_ss else xn      
        x = x + self.temporal(xn, xs, save)
        x = x + self.spatial(self.ns(x), save)
        x = x + self.ffn(self.nf(x))
        return x


class ISTVT(nn.Module):
    def __init__(self, seq_len=6, dim=728, depth=12, heads=8, feat=19,
                 num_classes=2, use_self_subtract=True, pretrained_backbone=True):
        super().__init__()
        self.extractor = build_feature_extractor(pretrained_backbone, dim)
        self.tokenizer = TokenEmbedding(seq_len, feat * feat, dim)
        self.blocks = nn.ModuleList([Block(dim, heads, use_ss=use_self_subtract)
                                     for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes))

    def forward(self, x, save=False):                       #x:(B,T,3,300,300)
        B, T = x.shape[:2]
        f = self.extractor(x.reshape(B * T, *x.shape[2:]))
        f = f.reshape(B, T, *f.shape[1:])
        t = self.tokenizer(f)
        for blk in self.blocks:
            t = blk(t, save)
        t = self.norm(t)
        return self.head(t[:, 0, 0, :])
