"""Neural networks for grid-based agents."""

from __future__ import annotations

import torch
from torch import nn


def heading_up(x: torch.Tensor) -> torch.Tensor:
    """Rotate each board so the snake's heading points up (row -1).

    x: (B, 4, H, W) grid observations. The heading is read from the neck: the
    head's neighbour with the largest body value (body = k / length fades from
    head to tail). `torch.rot90(k)` turns heading k (0 up, 1 right, 2 down,
    3 left) into "up", so straight / right / left then always mean the same
    direction on the rotated board.
    """
    b, _, h, w = x.shape
    flat = x[:, 0].reshape(b, -1).argmax(dim=1)
    r, c = flat // w, flat % w
    ar = torch.arange(b, device=x.device)
    # Pad by one cell so the four neighbour lookups are always in range (on real
    # boards the head is never on the wall border, but stay safe for any input).
    body = nn.functional.pad(x[:, 1], (1, 1, 1, 1))
    r, c = r + 1, c + 1
    # Neighbour values in direction order up, right, down, left.
    neighbours = torch.stack(
        [body[ar, r - 1, c], body[ar, r, c + 1], body[ar, r + 1, c], body[ar, r, c - 1]], dim=1
    )
    heading = (neighbours.argmax(dim=1) + 2) % 4
    out = torch.empty_like(x)
    for k in range(4):
        mask = heading == k
        if mask.any():
            out[mask] = torch.rot90(x[mask], k, dims=(2, 3))
    return out


def crop_around_head(z: torch.Tensor, head: torch.Tensor) -> torch.Tensor:
    """Window of side 2H-1 centred on the head, so the head is always the centre.

    z: (B, C, H, W) feature maps; head: (B, H, W) one-hot head channel.
    Cells outside the board are zero.
    """
    b, ch, h, w = z.shape
    flat = head.reshape(b, -1).argmax(dim=1)
    r, c = flat // w, flat % w
    zp = nn.functional.pad(z, (w - 1, w - 1, h - 1, h - 1))
    rows = r[:, None] + torch.arange(2 * h - 1, device=z.device)[None, :]
    cols = c[:, None] + torch.arange(2 * w - 1, device=z.device)[None, :]
    ar = torch.arange(b, device=z.device)[:, None, None]
    win = zp.permute(0, 2, 3, 1)[ar, rows[:, :, None], cols[:, None, :]]  # (B, 2H-1, 2W-1, C)
    return win.permute(0, 3, 1, 2)


class QNetwork(nn.Module):
    """Small CNN Q-network for Snake grid observations (N, 4, H, W).

    head="spatial" (default): a 1x1 conv squeezes the 64 feature maps to 16,
    which are flattened, so the dense layers know *where* the head, body and
    food are. Needs the board side `board = grid_size + 2`.

    head="avgpool": global average pooling (the first version). It works on any
    board size but throws away positions: beyond the 7x7 receptive field of the
    three convs the network cannot tell where the food is relative to the head.

    head="egocentric": the board is first rotated so the snake faces up
    (`heading_up`), and after the convs the feature maps are cropped to a
    window centred on the head (`crop_around_head`) before the dense layers.
    Positions are then relative to the head and its heading, so "food ahead"
    is the same input pattern wherever the snake is on the board.
    """

    def __init__(
        self,
        in_channels: int = 4,
        n_actions: int = 3,
        hidden: int = 128,
        head: str = "spatial",
        board: int = 12,
        channels: int = 32,
    ):
        super().__init__()
        c = channels
        trunk = [
            nn.Conv2d(in_channels, c, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(c, c, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(c, c, kernel_size=3, padding=1),
            nn.ReLU(),
        ]
        if head == "spatial":
            trunk += [nn.Conv2d(c, 16, kernel_size=1), nn.ReLU()]
            flat = 16 * board * board
            hidden = max(hidden, 256)
        elif head == "egocentric":
            trunk += [nn.Conv2d(c, 8, kernel_size=1), nn.ReLU()]
            flat = 8 * (2 * board - 1) ** 2
            hidden = max(hidden, 256)
        elif head == "avgpool":
            trunk += [nn.AdaptiveAvgPool2d(1)]
            flat = c
        else:
            raise ValueError(f"unknown head {head!r}")
        self.kind = head
        self.features = nn.Sequential(*trunk)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "egocentric":
            x = heading_up(x)
            return self.head(crop_around_head(self.features(x), x[:, 0]))
        return self.head(self.features(x))


class ActorCritic(nn.Module):
    """Shared-trunk CNN actor-critic for grid observations (N, 4, H, W)."""

    def __init__(self, in_channels: int = 4, n_actions: int = 3, hidden: int = 128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool2d((3, 3)),
            nn.Flatten(),
        )
        self.policy = nn.Sequential(nn.Linear(64 * 9, hidden), nn.ReLU(), nn.Linear(hidden, n_actions))
        self.value = nn.Sequential(nn.Linear(64 * 9, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.features(x)
        return self.policy(z), self.value(z).squeeze(-1)
