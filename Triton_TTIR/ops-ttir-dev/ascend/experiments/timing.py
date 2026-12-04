import math
import random

import torch


class TimedGraph:
    def __init__(self, launches, count=32):
        self.stream = torch.npu.Stream()
        self.graph = torch.npu.NPUGraph()
        self.count = count
        torch.npu.synchronize()
        with torch.npu.stream(self.stream):
            for launch in launches:
                launch()
            self.stream.synchronize()
            with torch.npu.graph(self.graph, stream=self.stream):
                for _ in range(count):
                    for launch in launches:
                        launch()
            self.graph.replay()
            self.stream.synchronize()
        self.ms_per_graph = self.elapsed(3) * count / 1000

    def elapsed(self, replays):
        with torch.npu.stream(self.stream):
            start, stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(replays):
                self.graph.replay()
            stop.record()
            stop.synchronize()
        return start.elapsed_time(stop) * 1000 / (replays * self.count)

    def sample(self, rep_ms):
        return self.elapsed(max(1, math.ceil(rep_ms / max(self.ms_per_graph, 0.001))))


def paired(versions, rounds, rep_ms, seed):
    order = random.Random(seed)
    raw = []
    for _ in range(rounds):
        names = list(versions)
        order.shuffle(names)
        times = {name: versions[name].sample(rep_ms) for name in names}
        raw.append(dict(order=names, us=times))
    return raw
