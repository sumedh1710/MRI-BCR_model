"""Run-2 3D Swin encoder with gland and periprostatic attention."""

from __future__ import annotations
import math
from functools import lru_cache
from typing import Any
import torch
from torch import nn
from torch.nn import functional as F

SWIN_CONFIG = dict(
    in_channels=3,
    patch_size=(2, 4, 4),
    embed_dim=24,
    depths=(2, 2, 2),
    num_heads=(2, 4, 8),
    window_size=(2, 4, 4),
    mlp_ratio=3.0,
    dropout=0.20,
    attention_dropout=0.10,
    drop_path_rate=0.10,
    risk_heads=4,
    risk_dim=64,
    projection_dim=32,
    use_risk_token=True,
    prior_beta_init=1.0,
    prior_beta_max=6.0,
    prior_floor=0.05,
)


def drop_path(
    x: torch.Tensor,
    drop_prob: float = 0.0,
    training: bool = False,
) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, probability: float) -> None:
        super().__init__()
        self.probability = probability

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.probability, self.training)


class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.activation = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop2(self.fc2(self.drop1(self.activation(self.fc1(x)))))


def window_partition(
    x: torch.Tensor,
    window_size: tuple[int, int, int],
) -> torch.Tensor:
    b, d, h, w, c = x.shape
    wd, wh, ww = window_size
    x = x.view(
        b,
        d // wd,
        wd,
        h // wh,
        wh,
        w // ww,
        ww,
        c,
    )
    return x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(-1, wd * wh * ww, c)


def window_reverse(
    windows: torch.Tensor,
    window_size: tuple[int, int, int],
    batch_size: int,
    depth: int,
    height: int,
    width: int,
) -> torch.Tensor:
    wd, wh, ww = window_size
    x = windows.view(
        batch_size,
        depth // wd,
        height // wh,
        width // ww,
        wd,
        wh,
        ww,
        -1,
    )
    return (
        x.permute(0, 1, 4, 2, 5, 3, 6, 7)
        .contiguous()
        .view(batch_size, depth, height, width, -1)
    )


def pad_to_window(
    x: torch.Tensor,
    window_size: tuple[int, int, int],
) -> tuple[torch.Tensor, tuple[int, int, int]]:
    _, d, h, w, _ = x.shape
    wd, wh, ww = window_size
    pd = (wd - d % wd) % wd
    ph = (wh - h % wh) % wh
    pw = (ww - w % ww) % ww
    if pd or ph or pw:
        x = F.pad(x, (0, 0, 0, pw, 0, ph, 0, pd))
    return x, (pd, ph, pw)


class WindowAttention3D(nn.Module):
    def __init__(
        self,
        dim: int,
        window_size: tuple[int, int, int],
        num_heads: int,
        attention_dropout: float,
        projection_dropout: float,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={num_heads}")
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.attention_dropout = nn.Dropout(attention_dropout)
        self.projection = nn.Linear(dim, dim)
        self.projection_dropout = nn.Dropout(projection_dropout)

        wd, wh, ww = window_size
        table_size = (2 * wd - 1) * (2 * wh - 1) * (2 * ww - 1)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros(table_size, num_heads)
        )

        coordinates = torch.stack(
            torch.meshgrid(
                torch.arange(wd),
                torch.arange(wh),
                torch.arange(ww),
                indexing="ij",
            )
        )
        coordinates_flat = torch.flatten(coordinates, 1)
        relative = coordinates_flat[:, :, None] - coordinates_flat[:, None, :]
        relative = relative.permute(1, 2, 0).contiguous()
        relative[:, :, 0] += wd - 1
        relative[:, :, 1] += wh - 1
        relative[:, :, 2] += ww - 1
        relative[:, :, 0] *= (2 * wh - 1) * (2 * ww - 1)
        relative[:, :, 1] *= 2 * ww - 1
        self.register_buffer(
            "relative_position_index",
            relative.sum(-1),
            persistent=False,
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        shift_mask: torch.Tensor | None = None,
        roi_key_mask: torch.Tensor | None = None,
        prior_key_values: torch.Tensor | None = None,
        prior_beta: torch.Tensor | None = None,
        prior_floor: float = 0.05,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_windows, tokens, channels = x.shape
        qkv = (
            self.qkv(x)
            .reshape(batch_windows, tokens, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        attention = (q * self.scale) @ k.transpose(-2, -1)

        relative_bias = self.relative_position_bias_table[
            self.relative_position_index.reshape(-1)
        ]
        relative_bias = relative_bias.view(tokens, tokens, self.num_heads).permute(
            2, 0, 1
        )
        attention = attention + relative_bias.unsqueeze(0)

        if shift_mask is not None:
            number_windows = shift_mask.shape[0]
            attention = attention.view(
                batch_windows // number_windows,
                number_windows,
                self.num_heads,
                tokens,
                tokens,
            )
            attention = attention + shift_mask.unsqueeze(0).unsqueeze(2)
            attention = attention.view(-1, self.num_heads, tokens, tokens)

        if prior_key_values is not None:
            if prior_key_values.shape != (batch_windows, tokens):
                raise ValueError(
                    f"Prior windows {tuple(prior_key_values.shape)} do not match "
                    f"attention windows {(batch_windows, tokens)}"
                )
            if prior_beta is None:
                raise ValueError(
                    "prior_beta is required when prior_key_values are supplied"
                )
            p = prior_key_values.to(dtype=attention.dtype).clamp(0.0, 1.0)
            soft_p = float(prior_floor) + (1.0 - float(prior_floor)) * p
            attention = (
                attention
                + prior_beta.to(attention.dtype)
                * torch.log(soft_p.clamp_min(1e-6))[:, None, None, :]
            )

        if roi_key_mask is not None:
            if roi_key_mask.shape != (batch_windows, tokens):
                raise ValueError(
                    f"ROI mask {tuple(roi_key_mask.shape)} does not match "
                    f"attention windows {(batch_windows, tokens)}"
                )
            attention = attention.masked_fill(~roi_key_mask[:, None, None, :], -100.0)

        attention = torch.softmax(attention, dim=-1)
        if roi_key_mask is not None:
            valid = roi_key_mask[:, None, None, :].to(attention.dtype)
            attention = attention * valid
            denom = attention.sum(dim=-1, keepdim=True)
            attention = torch.where(
                denom > 0,
                attention / denom.clamp_min(1e-12),
                torch.zeros_like(attention),
            )

        saved = attention.detach() if return_attention else None
        output = self.attention_dropout(attention) @ v
        output = output.transpose(1, 2).reshape(batch_windows, tokens, channels)
        output = self.projection_dropout(self.projection(output))
        return output, saved


def compute_shift_mask(
    depth: int,
    height: int,
    width: int,
    window_size: tuple[int, int, int],
    shift_size: tuple[int, int, int],
    device: torch.device,
) -> torch.Tensor | None:
    if not any(shift_size):
        return None

    wd, wh, ww = window_size
    sd, sh, sw = shift_size
    mask = torch.zeros((1, depth, height, width, 1), device=device)
    d_slices = (slice(0, -wd), slice(-wd, -sd), slice(-sd, None))
    h_slices = (slice(0, -wh), slice(-wh, -sh), slice(-sh, None))
    w_slices = (slice(0, -ww), slice(-ww, -sw), slice(-sw, None))

    counter = 0
    for ds in d_slices:
        for hs in h_slices:
            for ws in w_slices:
                mask[:, ds, hs, ws, :] = counter
                counter += 1

    windows = window_partition(mask, window_size).squeeze(-1)
    attention_mask = windows.unsqueeze(1) - windows.unsqueeze(2)
    return attention_mask.masked_fill(attention_mask != 0, -100.0).masked_fill(
        attention_mask == 0, 0.0
    )


class SwinBlock3D(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: tuple[int, int, int],
        shifted: bool,
        mlp_ratio: float,
        dropout: float,
        attention_dropout: float,
        drop_path_probability: float,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.shift_size = tuple(size // 2 if shifted else 0 for size in window_size)
        self.norm1 = nn.LayerNorm(dim)
        self.attention = WindowAttention3D(
            dim,
            window_size,
            num_heads,
            attention_dropout,
            dropout,
        )
        self.drop_path = DropPath(drop_path_probability)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), dropout)

    def forward(
        self,
        x: torch.Tensor,
        roi_mask: torch.Tensor,
        prior_map: torch.Tensor,
        prior_beta: torch.Tensor,
        prior_floor: float,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any] | None]:
        if roi_mask.ndim != 5 or roi_mask.shape[-1] != 1:
            raise ValueError(f"roi_mask must be B,D,H,W,1; got {tuple(roi_mask.shape)}")
        if prior_map.shape != roi_mask.shape:
            raise ValueError(
                f"prior_map {tuple(prior_map.shape)} must match roi_mask {tuple(roi_mask.shape)}"
            )

        roi_float = roi_mask.to(x.dtype)
        prior_map = prior_map.to(x.dtype).clamp(0.0, 1.0) * roi_float
        x = x * roi_float
        shortcut = x
        x = self.norm1(x) * roi_float
        original_d, original_h, original_w = x.shape[1:4]

        x, (pd, ph, pw) = pad_to_window(x, self.window_size)
        if pd or ph or pw:
            roi_mask = (
                F.pad(roi_mask.to(x.dtype), (0, 0, 0, pw, 0, ph, 0, pd), value=0.0)
                > 0.5
            )
            prior_map = F.pad(prior_map, (0, 0, 0, pw, 0, ph, 0, pd), value=0.0)

        _, padded_d, padded_h, padded_w, _ = x.shape
        if any(self.shift_size):
            shifts = tuple(-v for v in self.shift_size)
            shifted_x = torch.roll(x, shifts=shifts, dims=(1, 2, 3))
            shifted_roi = torch.roll(roi_mask, shifts=shifts, dims=(1, 2, 3))
            shifted_prior = torch.roll(prior_map, shifts=shifts, dims=(1, 2, 3))
        else:
            shifted_x = x
            shifted_roi = roi_mask
            shifted_prior = prior_map

        windows = window_partition(shifted_x, self.window_size)
        roi_windows = (
            window_partition(shifted_roi.to(x.dtype), self.window_size).squeeze(-1)
            > 0.5
        )
        prior_windows = (
            window_partition(shifted_prior.to(x.dtype), self.window_size)
            .squeeze(-1)
            .clamp(0.0, 1.0)
        )

        shift_mask = compute_shift_mask(
            padded_d, padded_h, padded_w, self.window_size, self.shift_size, x.device
        )
        attended, attention = self.attention(
            windows,
            shift_mask=shift_mask,
            roi_key_mask=roi_windows,
            prior_key_values=prior_windows,
            prior_beta=prior_beta,
            prior_floor=prior_floor,
            return_attention=return_attention,
        )
        shifted_x = window_reverse(
            attended, self.window_size, x.shape[0], padded_d, padded_h, padded_w
        )
        x = (
            torch.roll(shifted_x, shifts=self.shift_size, dims=(1, 2, 3))
            if any(self.shift_size)
            else shifted_x
        )
        x = x[:, :original_d, :original_h, :original_w, :]
        roi_original = roi_mask[:, :original_d, :original_h, :original_w, :].to(x.dtype)
        x = (shortcut + self.drop_path(x)) * roi_original
        x = (x + self.drop_path(self.mlp(self.norm2(x)))) * roi_original

        info = None
        if return_attention and attention is not None:
            info = {
                "attention": attention,
                "roi_windows": roi_windows.detach(),
                "prior_windows": prior_windows.detach(),
                "prior_beta": float(prior_beta.detach().cpu().item()),
                "window_size": self.window_size,
                "shift_size": self.shift_size,
                "padded_shape": (padded_d, padded_h, padded_w),
                "original_shape": (original_d, original_h, original_w),
                "batch_size": int(x.shape[0]),
            }
        return x, info


class PatchMerging3D(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.reduction = nn.Linear(8 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(8 * dim)

    def forward(
        self,
        x: torch.Tensor,
        roi_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, d, h, w, _ = x.shape
        pd, ph, pw = d % 2, h % 2, w % 2
        if pd or ph or pw:
            x = F.pad(x, (0, 0, 0, pw, 0, ph, 0, pd))
            roi_mask = (
                F.pad(
                    roi_mask.to(x.dtype),
                    (0, 0, 0, pw, 0, ph, 0, pd),
                    value=0.0,
                )
                > 0.5
            )

        pieces = [
            x[:, z::2, y::2, xx::2, :]
            for z in range(2)
            for y in range(2)
            for xx in range(2)
        ]
        x = self.reduction(self.norm(torch.cat(pieces, dim=-1)))

        roi_pieces = [
            roi_mask[:, z::2, y::2, xx::2, :]
            for z in range(2)
            for y in range(2)
            for xx in range(2)
        ]
        merged_roi = torch.stack(roi_pieces, dim=0).any(dim=0)
        return x * merged_roi.to(x.dtype), merged_roi


class RiskTokenModule(nn.Module):
    """Pool spatial features using the supplied attention prior."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        risk_dim: int,
        dropout: float,
        prior_beta_init: float,
        prior_beta_max: float,
        prior_floor: float,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(
                f"risk token dim={dim} must be divisible by heads={num_heads}"
            )
        self.num_heads = int(num_heads)
        self.prior_beta_max = float(prior_beta_max)
        self.prior_floor = float(prior_floor)
        fraction = min(
            max(float(prior_beta_init) / self.prior_beta_max, 1e-6), 1 - 1e-6
        )
        self.prior_beta_raw = nn.Parameter(
            torch.tensor(math.log(fraction / (1.0 - fraction)), dtype=torch.float32)
        )

        self.risk_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.risk_token, std=0.02)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attention = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.post_attn_norm = nn.LayerNorm(dim)
        self.token_mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.global_norm = nn.LayerNorm(dim)
        self.fusion = nn.Sequential(
            nn.Linear(dim * 2, risk_dim),
            nn.LayerNorm(risk_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def prior_beta(self) -> torch.Tensor:
        return self.prior_beta_max * torch.sigmoid(self.prior_beta_raw)

    def forward(
        self,
        tokens: torch.Tensor,
        gland_mask: torch.Tensor,
        prior_values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gland_mask = gland_mask.bool()
        if prior_values.shape != gland_mask.shape:
            raise ValueError(
                f"Risk prior shape {tuple(prior_values.shape)} != gland mask {tuple(gland_mask.shape)}"
            )
        if (~gland_mask).all(dim=1).any():
            raise ValueError("At least one sample has no valid TRUE-gland token.")

        b, token_count, _ = tokens.shape
        query = self.risk_token.expand(b, -1, -1)
        kv = self.norm_kv(tokens)

        p = prior_values.to(tokens.dtype).clamp(0.0, 1.0)
        soft_p = self.prior_floor + (1.0 - self.prior_floor) * p
        bias = self.prior_beta().to(tokens.dtype) * torch.log(soft_p.clamp_min(1e-6))
        bias = bias.masked_fill(~gland_mask, -10000.0)

        attn_mask = (
            bias[:, None, None, :]
            .expand(b, self.num_heads, 1, token_count)
            .reshape(b * self.num_heads, 1, token_count)
        )

        attended, weights = self.cross_attention(
            query=self.norm_q(query),
            key=kv,
            value=kv,
            attn_mask=attn_mask,
            need_weights=True,
            average_attn_weights=False,
        )

        valid = gland_mask[:, None, None, :].to(weights.dtype)
        weights = weights * valid
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        attended = query + attended
        attended = attended + self.token_mlp(self.post_attn_norm(attended))
        attended = self.post_attn_norm(attended[:, 0])

        gland_weights = gland_mask.to(tokens.dtype)
        global_feature = (tokens * gland_weights.unsqueeze(-1)).sum(
            1
        ) / gland_weights.sum(1, keepdim=True).clamp_min(1.0)
        global_feature = self.global_norm(global_feature)

        risk_embedding = self.fusion(torch.cat([attended, global_feature], dim=1))
        return risk_embedding, weights


class TinySwin3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        patch_size: tuple[int, int, int],
        embed_dim: int,
        depths: tuple[int, ...],
        num_heads: tuple[int, ...],
        window_size: tuple[int, int, int],
        mlp_ratio: float,
        dropout: float,
        attention_dropout: float,
        drop_path_rate: float,
        risk_heads: int,
        risk_dim: int,
        projection_dim: int,
        use_risk_token: bool,
        prior_beta_init: float,
        prior_beta_max: float,
        prior_floor: float,
    ) -> None:
        super().__init__()
        if len(depths) != len(num_heads):
            raise ValueError("depths and num_heads must have equal length")
        self.patch_size = patch_size
        self.use_risk_token = use_risk_token
        self.prior_beta_max = float(prior_beta_max)
        self.prior_floor = float(prior_floor)
        self.attention_gate = "TRUE_GLAND_HARD_SUPPORT_PLUS_LESION_SOFT_PRIOR"
        init_fraction = min(
            max(float(prior_beta_init) / self.prior_beta_max, 1e-6), 1 - 1e-6
        )
        init_raw = math.log(init_fraction / (1.0 - init_fraction))
        self.stage_prior_raw = nn.ParameterList(
            [nn.Parameter(torch.tensor(init_raw, dtype=torch.float32)) for _ in depths]
        )
        self.patch_embed = nn.Conv3d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.patch_norm = nn.LayerNorm(embed_dim)
        self.input_dropout = nn.Dropout(dropout)
        path_rates = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        path_index = 0
        self.stages = nn.ModuleList()
        self.mergers = nn.ModuleList()
        current_dim = embed_dim
        for stage_index, depth in enumerate(depths):
            blocks = nn.ModuleList()
            for block_index in range(depth):
                blocks.append(
                    SwinBlock3D(
                        dim=current_dim,
                        num_heads=num_heads[stage_index],
                        window_size=window_size,
                        shifted=bool(block_index % 2),
                        mlp_ratio=mlp_ratio,
                        dropout=dropout,
                        attention_dropout=attention_dropout,
                        drop_path_probability=path_rates[path_index],
                    )
                )
                path_index += 1
            self.stages.append(blocks)
            if stage_index < len(depths) - 1:
                self.mergers.append(PatchMerging3D(current_dim))
                current_dim *= 2
        self.final_dim = current_dim
        self.norm = nn.LayerNorm(current_dim)
        self.gradcam_target = nn.Identity()
        self.risk_module = RiskTokenModule(
            current_dim,
            risk_heads,
            risk_dim,
            dropout,
            prior_beta_init=prior_beta_init,
            prior_beta_max=prior_beta_max,
            prior_floor=prior_floor,
        )
        self.mean_pool_projection = nn.Sequential(
            nn.Linear(current_dim, risk_dim),
            nn.LayerNorm(risk_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        hidden = max(32, risk_dim // 2)
        self.classifier = nn.Sequential(
            nn.Linear(risk_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.projector = nn.Sequential(
            nn.Linear(risk_dim, risk_dim),
            nn.LayerNorm(risk_dim),
            nn.GELU(),
            nn.Linear(risk_dim, projection_dim),
        )
        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv3d):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    @staticmethod
    def _merge_token_mask(mask: torch.Tensor) -> torch.Tensor:
        """Downsample a B,D,H,W,1 boolean token mask exactly like PatchMerging3D."""
        if mask.ndim != 5 or mask.shape[-1] != 1:
            raise ValueError(f"token mask must be B,D,H,W,1; got {tuple(mask.shape)}")
        _, d, h, w, _ = mask.shape
        pd, ph, pw = d % 2, h % 2, w % 2
        if pd or ph or pw:
            mask = (
                F.pad(
                    mask.to(torch.float32),
                    (0, 0, 0, pw, 0, ph, 0, pd),
                    value=0.0,
                )
                > 0.5
            )
        pieces = [
            mask[:, z::2, y::2, xx::2, :]
            for z in range(2)
            for y in range(2)
            for xx in range(2)
        ]
        return torch.stack(pieces, dim=0).any(dim=0)

    def stage_prior_beta(self, stage_index: int) -> torch.Tensor:
        return self.prior_beta_max * torch.sigmoid(self.stage_prior_raw[stage_index])

    @staticmethod
    def _merge_token_prior(prior: torch.Tensor) -> torch.Tensor:
        """Average a B,D,H,W,1 continuous prior through the same 2x merging grid."""
        if prior.ndim != 5 or prior.shape[-1] != 1:
            raise ValueError(f"token prior must be B,D,H,W,1; got {tuple(prior.shape)}")
        _, d, h, w, _ = prior.shape
        pd, ph, pw = d % 2, h % 2, w % 2
        if pd or ph or pw:
            prior = F.pad(prior, (0, 0, 0, pw, 0, ph, 0, pd), value=0.0)
        pieces = [
            prior[:, z::2, y::2, xx::2, :]
            for z in range(2)
            for y in range(2)
            for xx in range(2)
        ]
        return torch.stack(pieces, dim=0).mean(dim=0).clamp(0.0, 1.0)

    def prior_strengths(self) -> dict[str, Any]:
        return {
            "swin_stage_beta": [
                float(self.stage_prior_beta(i).detach().cpu().item())
                for i in range(len(self.stage_prior_raw))
            ],
            "risk_token_beta": float(
                self.risk_module.prior_beta().detach().cpu().item()
            ),
            "beta_max": float(self.prior_beta_max),
            "prior_floor": float(self.prior_floor),
        }

    def forward(self, x: torch.Tensor, return_attention: bool = False):

        if x.shape[1] < 5:
            raise ValueError(
                f"Lesion-soft-prior A5 requires 5 packed channels; got {tuple(x.shape)}"
            )
        gland_vox = x[:, 2:3] > 0.5
        prior_vox = x[:, 4:5].clamp(0.0, 1.0)
        if (prior_vox > 1e-6).logical_and(~gland_vox).any():
            raise ValueError("Lesion soft prior is nonzero outside TRUE gland.")

        gland_mask_cf = (
            F.max_pool3d(
                gland_vox.to(x.dtype),
                kernel_size=self.patch_size,
                stride=self.patch_size,
            )
            > 0.5
        )
        prior_cf = F.avg_pool3d(
            prior_vox.to(x.dtype), kernel_size=self.patch_size, stride=self.patch_size
        ).clamp(0.0, 1.0)
        gland_mask = gland_mask_cf.permute(0, 2, 3, 4, 1).contiguous()
        prior_map = prior_cf.permute(0, 2, 3, 4, 1).contiguous() * gland_mask.to(
            x.dtype
        )

        x = self.patch_embed(x[:, :3]).permute(0, 2, 3, 4, 1)
        x = self.input_dropout(self.patch_norm(x)) * gland_mask.to(x.dtype)

        final_stage_attention = []
        for stage_index, blocks in enumerate(self.stages):
            beta = self.stage_prior_beta(stage_index)
            for block in blocks:
                collect = return_attention and stage_index == len(self.stages) - 1
                x, info = block(
                    x,
                    gland_mask,
                    prior_map,
                    prior_beta=beta,
                    prior_floor=self.prior_floor,
                    return_attention=collect,
                )
                if info is not None:
                    final_stage_attention.append(info)
            if stage_index < len(self.stages) - 1:
                prior_map = self._merge_token_prior(prior_map)
                x, gland_mask = self.mergers[stage_index](x, gland_mask)
                prior_map = prior_map * gland_mask.to(prior_map.dtype)

        x = self.gradcam_target(self.norm(x) * gland_mask.to(x.dtype))
        tokens = x.reshape(x.shape[0], -1, x.shape[-1])
        gland_valid = gland_mask.reshape(gland_mask.shape[0], -1).bool()
        prior_valid = prior_map.reshape(prior_map.shape[0], -1).clamp(0.0, 1.0)

        if self.use_risk_token:
            pooled, risk_attention = self.risk_module(
                tokens,
                gland_mask=gland_valid,
                prior_values=prior_valid,
            )
        else:
            weights = gland_valid.to(tokens.dtype)
            mean_feature = (tokens * weights.unsqueeze(-1)).sum(1) / weights.sum(
                1, keepdim=True
            ).clamp_min(1.0)
            pooled = self.mean_pool_projection(mean_feature)
            risk_attention = weights / weights.sum(1, keepdim=True).clamp_min(1.0)

        projection = F.normalize(self.projector(pooled), dim=1)
        logits = self.classifier(pooled).squeeze(1)
        return (
            logits,
            final_stage_attention if return_attention else None,
            pooled,
            projection,
            risk_attention,
            tuple(gland_mask.shape[1:4]),
        )


class ContextSwin:
    """Factory for a TinySwin3D subclass that changes ONLY the mask semantics.
    All trainable layers/parameter keys remain identical to the original network.
    """

    @staticmethod
    def build_class(Original):
        class TinySwinContext(Original):
            def forward(self, x: torch.Tensor, return_attention: bool = False):
                if x.ndim != 5 or x.shape[1] != 5:
                    raise ValueError(
                        f"Expected packed 5 channels, got {tuple(x.shape)}"
                    )
                true_gland = x[:, 2:3] > 0.5
                support_vox = x[:, 3:4] > 0.5
                bias_vox = x[:, 4:5].clamp(0, 1)
                if (true_gland & ~support_vox).any():
                    raise ValueError("Context support excludes true gland")
                if ((bias_vox > 1e-6) & ~support_vox).any():
                    raise ValueError("Prior outside context")

                roi_cf = (
                    F.max_pool3d(
                        support_vox.float(),
                        kernel_size=self.patch_size,
                        stride=self.patch_size,
                    )
                    > 0.5
                )
                bias_cf = F.avg_pool3d(
                    bias_vox.float(),
                    kernel_size=self.patch_size,
                    stride=self.patch_size,
                ).clamp(0, 1)
                roi = roi_cf.permute(0, 2, 3, 4, 1).contiguous()
                bias = bias_cf.permute(0, 2, 3, 4, 1).contiguous() * roi.to(x.dtype)
                h = self.patch_embed(x[:, :3]).permute(0, 2, 3, 4, 1)
                h = self.input_dropout(self.patch_norm(h)) * roi.to(h.dtype)
                final_attention = []
                for si, blocks in enumerate(self.stages):
                    beta = self.stage_prior_beta(si)
                    for blk in blocks:
                        collect = return_attention and si == len(self.stages) - 1
                        h, info = blk(
                            h,
                            roi,
                            bias,
                            prior_beta=beta,
                            prior_floor=self.prior_floor,
                            return_attention=collect,
                        )
                        if info is not None:
                            final_attention.append(info)
                    if si < len(self.stages) - 1:
                        bias = self._merge_token_prior(bias)
                        h, roi = self.mergers[si](h, roi)
                        bias = bias * roi.to(bias.dtype)
                h = self.gradcam_target(self.norm(h) * roi.to(h.dtype))
                tokens = h.reshape(h.shape[0], -1, h.shape[-1])
                roi_valid = roi.reshape(roi.shape[0], -1).bool()
                bias_valid = bias.reshape(bias.shape[0], -1).clamp(0, 1)
                if self.use_risk_token:
                    pooled, attn = self.risk_module(
                        tokens, gland_mask=roi_valid, prior_values=bias_valid
                    )
                else:
                    w = roi_valid.to(tokens.dtype)
                    average = (tokens * w.unsqueeze(-1)).sum(1) / w.sum(
                        1, keepdim=True
                    ).clamp_min(1)
                    pooled = self.mean_pool_projection(average)
                    attn = w / w.sum(1, keepdim=True).clamp_min(1)
                proj = F.normalize(self.projector(pooled), dim=1)
                cls = self.classifier(pooled).squeeze(1)
                return (
                    cls,
                    final_attention if return_attention else None,
                    pooled,
                    proj,
                    attn,
                    tuple(roi.shape[1:4]),
                )

        return TinySwinContext


def load_encoder(checkpoint: dict, device: torch.device) -> nn.Module:
    """Rebuild the exact label-free Run-2 model from its state dictionary."""
    if int(checkpoint.get("epoch", -1)) != 110:
        raise ValueError("Expected Run-2 SSL epoch 110 checkpoint")
    if checkpoint.get("swin_config") != SWIN_CONFIG:
        raise ValueError("Encoder architecture/configuration differs from Run-2")
    if checkpoint.get("clinical_supervision_in_ssl") is not False:
        raise ValueError("Expected label-free SSL checkpoint")
    model = ContextSwin.build_class(TinySwin3D)(**SWIN_CONFIG)
    model.load_state_dict(checkpoint["encoder_state_dict"], strict=True)
    return model.to(device).eval()
