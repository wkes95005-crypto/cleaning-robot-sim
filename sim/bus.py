"""Simulated wireless link between the robots and the console.

Every message arrives `latency` ticks late. Optionally simulates realistic wireless degradation:
random packet loss (`drop_rate`), variable latency jitter (`jitter`), and weak-signal dead zones
(e.g. inside the back storage room).
"""
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass, field

# High-priority operator / safety topics that use reliable ACK retransmission (not dropped randomly)
RELIABLE_TOPICS = {"voice_text", "assign", "cancel", "dock", "hold", "park"}


@dataclass
class Message:
    sender: str
    to: str
    topic: str
    payload: dict = field(default_factory=dict)
    sent: int = 0


class Bus:
    def __init__(self, latency=1, drop_rate=0.0, jitter=0, weak_zones=None, weak_drop_rate=0.25, seed=0):
        self.latency = int(latency)
        self.drop_rate = float(drop_rate)
        self.jitter = int(jitter)
        self.weak_zones = set(weak_zones or ())
        self.weak_drop_rate = float(weak_drop_rate)
        self.rng = random.Random(f"{seed}-bus")
        self.tick = 0
        self.sent = 0
        self.dropped = 0
        self._queues = defaultdict(list)
        self.zone_lookup = None  # optional callable(robot_id) -> zone_name

    def send(self, sender, to, topic, payload=None):
        self.sent += 1
        # Simulate packet loss on telemetry/non-reliable topics (or when in a weak zone)
        if topic not in RELIABLE_TOPICS:
            prob = self.drop_rate
            if self.weak_zones and self.zone_lookup:
                rid = sender if sender != "console" else to
                if self.zone_lookup(rid) in self.weak_zones:
                    prob = max(prob, self.weak_drop_rate)
            if prob > 0 and self.rng.random() < prob:
                self.dropped += 1
                return False
        delay = self.latency + (self.rng.randint(0, self.jitter) if self.jitter > 0 else 0)
        msg = Message(sender, to, topic, payload or {}, self.tick)
        self._queues[to].append((self.tick + delay, msg))
        return True

    def receive(self, to):
        queue = self._queues[to]
        ready = [m for t, m in queue if t <= self.tick]
        self._queues[to] = [(t, m) for t, m in queue if t > self.tick]
        return ready
