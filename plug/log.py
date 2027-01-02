"""Remember everything needed to rebuild a stage: all tokens, and every grid sent to each stage.

The memory inside a worker dies with it. But that memory was made by reading
grids, and we were the ones who sent them. Send the same grids to another
worker with the same layers, and it ends up with the same memory.

The log is cheap: 896 numbers per token and stage, so 1000 tokens and 3 stages
take about 11 MB.
"""

import torch


class Log:
    """The log of one conversation. `talk` is its number, always 0 unless you use line.py."""

    def __init__(self, stages, talk=0):
        self.stages = stages
        self.talk = talk
        self.diary_number = None      # its number in the diary, if there is one
        self.seconds_per_token = None  # how fast a protected stage read the question, for `auto`
        self.hops = []                # the visits of the newest token, see hop()
        self.clear()

    def clear(self):
        """Forget the conversation, for a new question."""
        # New lists, instead of emptying the old ones: the thread that feeds
        # the warm spare may be reading an old one at this very moment.
        self.tokens = []
        self.grids = [[] for _ in range(self.stages)]

    def add(self, stage, grid):
        """Call this BEFORE sending the grid. If the worker dies while reading it, we still have it."""
        self.grids[stage].append(grid)

    def length(self, stage):
        """How many tokens were logged for this stage."""
        return sum(grid.shape[1] for grid in self.grids[stage])

    def since(self, stage, position):
        """Everything sent to a stage from token `position` on, as one grid."""
        pieces = []
        start = 0  # the position of the first token in this grid
        for grid in self.grids[stage]:
            end = start + grid.shape[1]
            if end > position:
                pieces.append(grid[:, max(0, position - start):])
            start = end
        return torch.cat(pieces, dim=1) if pieces else torch.zeros(1, 0, 0)

    def hop(self, stage, began, seconds, work=None):
        """Note one visit to a worker: when it began, how long it took, and how long the worker
        says it was computing. The rest was spent on the way. After a death, `work` is None."""
        self.hops.append({"stage": stage, "began": began, "ms": round(1000 * seconds, 2),
                          "work": None if work is None else round(1000 * work, 2)})

    def take_hops(self):
        """All visits since the last time we asked."""
        hops, self.hops = self.hops, []
        return hops

    def bytes(self):
        """How much room all grids take: 4 bytes for each number."""
        return sum(4 * grid.numel() for grids in self.grids for grid in grids)
