from torch import nn


class Block(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch))

    def forward(self, x):
        return (x + self.body(x)).relu()   # residual connection


class ChessNet(nn.Module):
    def __init__(self, ch=64, blocks=6):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(18, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU())
        self.tower = nn.Sequential(*[Block(ch) for _ in range(blocks)])
        self.policy = nn.Conv2d(ch, 73, 1)
        self.value = nn.Sequential(
            nn.Conv2d(ch, 8, 1), nn.ReLU(), nn.Flatten(),
            nn.Linear(8 * 64, 64), nn.ReLU(), nn.Linear(64, 3))

    def forward(self, x):
        x = self.tower(self.stem(x))
        # order must match move_to_index: from_square * 73 + plane
        policy = self.policy(x).permute(0, 2, 3, 1).flatten(1)
        return policy, self.value(x)