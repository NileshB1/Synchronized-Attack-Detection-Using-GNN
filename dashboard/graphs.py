"""Graph pictures for the dashboard: one episode as the model sees it, and the infrastructure
around it. Both are drawn from the generator's output files."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

INK, MUTED = "#0b0b0b", "#52514e"
GREEN, RED, BLUE, ORANGE = "#1f9d55", "#c0392b", "#2a78d6", "#eb6834"
DARK = "#111214"
DARK_GREEN, DARK_ORANGE, DARK_BLUE, DARK_EDGE = "#4fd1a1", "#f5a623", "#4c7dff", "#5b5e66"


@dataclass
class Infrastructure:
    network_of: dict[str, str] = field(default_factory=dict)
    image_of: dict[str, str] = field(default_factory=dict)
    storage_of: dict[str, str] = field(default_factory=dict)  # backup image -> storage pool
    vms_on: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))

    def pool(self, vm: str) -> str:
        return self.storage_of[self.image_of[vm]]


def load_infrastructure(folder: Path) -> Infrastructure:
    edges = pd.read_csv(folder / "infrastructure_graph_edges.csv")
    infra = Infrastructure()
    for source, target in zip(edges["source"], edges["target"], strict=True):
        if target.startswith("network_"):
            infra.network_of[source] = target
            infra.vms_on[target].append(source)
        elif target.startswith("image_"):
            infra.image_of[source] = target
        elif target.startswith("storage_"):
            infra.storage_of[source] = target
    return infra


def load_episodes(folder: Path) -> pd.DataFrame:
    """Flagged events with an episode, in time order."""
    events = pd.read_csv(folder / "synthetic_backup_telemetry.csv",
                         usecols=["vm", "timestamp_hours", "episode_id", "label"])
    events = events[events["episode_id"].notna()]
    return events.sort_values(["episode_id", "timestamp_hours"]).reset_index(drop=True)


def _number(node: str) -> str:
    return node.rsplit("_", 1)[-1]


def _gap(hours: float) -> str:
    return f"+{hours * 60:.0f} min" if hours < 1 else f"+{hours:.1f} h"


def episode_graph(events: pd.DataFrame, infra: Infrastructure, title: str):
    """Networks on top, VMs in event order, their backup images and storage pools below.

    Red arrows follow the events in time order with the gap between them; a campaign moves
    along shared networks or storage pools, coincidental events jump around.
    """
    vms = list(dict.fromkeys(events["vm"]))
    start = events["timestamp_hours"].min()
    times = dict(zip(events["vm"], events["timestamp_hours"] - start, strict=True))
    x = {vm: float(i) for i, vm in enumerate(vms)}
    nets, pools = defaultdict(list), defaultdict(list)
    for vm in vms:
        nets[infra.network_of[vm]].append(x[vm])
        pools[infra.pool(vm)].append(x[vm])
    net_x = {n: sum(v) / len(v) for n, v in nets.items()}
    pool_x = {p: sum(v) / len(v) for p, v in pools.items()}
    _spread(net_x)
    _spread(pool_x)

    y_net, y_vm, y_img, y_pool = 3.2, 2.0, 0.9, -0.2
    fig, ax = plt.subplots(figsize=(max(5.5, 1.6 * len(vms) + 1.5), 5.6))

    def box(px, py, text, edge=INK, face="white", width=1.0):
        ax.text(px, py, text, ha="center", va="center", fontsize=8, color=INK, zorder=3,
                bbox={"boxstyle": "round,pad=0.4", "fc": face, "ec": edge, "lw": width})

    def arrow(x1, y1, x2, y2, colour, rad=0.0, width=1.1, shrink=14):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=2,
                    arrowprops={"arrowstyle": "-|>", "color": colour, "lw": width,
                                "connectionstyle": f"arc3,rad={rad}",
                                "shrinkA": shrink, "shrinkB": shrink})

    for vm in vms:
        net, img, pool = infra.network_of[vm], infra.image_of[vm], infra.pool(vm)
        arrow(net_x[net], y_net, x[vm], y_vm, INK)
        arrow(x[vm], y_img, x[vm], y_vm, GREEN)
        arrow(x[vm], y_img, pool_x[pool], y_pool, MUTED, width=0.9)
        box(x[vm], y_vm, f"VM {_number(vm)}\nt {_gap(times[vm])}" if times[vm] else
            f"VM {_number(vm)}\nfirst event")
        box(x[vm], y_img, f"backup {_number(img)}  (!)", edge=RED, face="#fdecea", width=1.6)
    for net, px in net_x.items():
        shared = len(nets[net]) > 1
        box(px, y_net, f"network {_number(net)}", edge=BLUE if shared else INK,
            face="#eaf1fb" if shared else "white", width=1.6 if shared else 1.0)
    for pool, px in pool_x.items():
        shared = len(pools[pool]) > 1
        box(px, y_pool, f"storage {_number(pool)}", edge=ORANGE if shared else MUTED,
            face="#fdf0e8" if shared else "white", width=1.6 if shared else 1.0)

    for a, b in pairwise(vms):
        arrow(x[a], y_vm, x[b], y_vm, RED, rad=0.45, width=1.6, shrink=22)
        ax.text((x[a] + x[b]) / 2, y_vm - 0.66, _gap(times[b] - times[a]), ha="center",
                fontsize=7, color=RED, zorder=4)

    ax.set_xlim(-0.8, max(len(vms) - 0.2, max(net_x.values()) + 0.8, 3))
    ax.set_ylim(-0.7, 3.7)
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.legend(handles=[
        Line2D([], [], color=INK, label="VM attached to network"),
        Line2D([], [], color=GREEN, label="backup of VM"),
        Line2D([], [], color=MUTED, label="backup stored on pool"),
        Line2D([], [], color=RED, lw=1.6, label="next flagged event"),
        Line2D([], [], color=BLUE, lw=0, marker="s", mfc="#eaf1fb", label="shared network"),
        Line2D([], [], color=ORANGE, lw=0, marker="s", mfc="#fdf0e8", label="shared storage pool"),
    ], loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def _spread(positions: dict[str, float], gap: float = 1.0) -> None:
    """Push resource boxes apart when two of them land on the same spot."""
    taken: list[float] = []
    for key in sorted(positions, key=positions.get):
        px = positions[key]
        while any(abs(px - t) < gap for t in taken):
            px += gap
        positions[key] = px
        taken.append(px)


def infrastructure_view(events: pd.DataFrame, infra: Infrastructure, per_network: int = 48):
    """Dark radial picture of the networks the episode touches and all the VMs on them.

    Flagged VMs are orange and numbered in event order. Dashed lines join flagged VMs that
    share a storage pool, red dashed arrows follow the events in time.
    """
    flagged = list(dict.fromkeys(events["vm"]))
    order = {vm: i + 1 for i, vm in enumerate(flagged)}
    nets = list(dict.fromkeys(infra.network_of[vm] for vm in flagged))
    k = len(nets)
    ring = 2.4 if k == 1 else 1.3
    spacing = max(3.2, ring * 2.6 / (2 * math.sin(math.pi / k))) if k > 1 else 0.0

    fig, ax = plt.subplots(figsize=(8, 8), facecolor=DARK)
    ax.set_facecolor(DARK)
    pos = {}
    if k > 1:
        ax.scatter([0], [0], s=160, marker="h", color="#c9ccd1", zorder=4)
        ax.text(0, -0.35, "core", ha="center", va="top", fontsize=7, color="#8a8f98")
    for i, net in enumerate(nets):
        # Two networks sit side by side, more go round a circle.
        angle = 2 * math.pi * i / k + (0 if k == 2 else math.pi / 2)
        hx, hy = spacing * math.cos(angle), spacing * math.sin(angle)
        if k > 1:
            ax.plot([0, hx], [0, hy], color=DARK_EDGE, lw=1.0, zorder=1)
        mine = [vm for vm in flagged if infra.network_of[vm] == net]
        others = sorted(set(infra.vms_on[net]) - set(mine), key=_number)
        others = others[: max(0, per_network - len(mine))]
        # Spread the flagged VMs evenly around the ring.
        total = len(mine) + len(others)
        slots = {round(i * total / len(mine)): vm for i, vm in enumerate(mine)}
        rest = iter(others)
        members = [slots[j] if j in slots else next(rest) for j in range(total)]
        for j, vm in enumerate(members):
            a = 2 * math.pi * j / len(members)
            r = ring * (1.0 if j % 2 == 0 else 1.18)
            pos[vm] = (hx + r * math.cos(a), hy + r * math.sin(a))
            ax.plot([hx, pos[vm][0]], [hy, pos[vm][1]], color=DARK_EDGE, lw=0.5, zorder=1)
        healthy = [pos[vm] for vm in members if vm not in order]
        ax.scatter([p[0] for p in healthy], [p[1] for p in healthy], s=26, color=DARK_GREEN,
                   edgecolor=DARK, linewidth=0.5, zorder=3)
        ax.scatter([hx], [hy], s=110, marker="s", color=DARK_BLUE, zorder=4)
        ax.text(hx, hy - 0.3, f"network {_number(net)}", ha="center", va="top", fontsize=7,
                color="#9fb4ff", zorder=5)

    for i, a in enumerate(flagged):
        for b in flagged[i + 1:]:
            if infra.pool(a) == infra.pool(b):
                ax.plot(*zip(pos[a], pos[b], strict=True), color=DARK_ORANGE, lw=1.2, ls="--",
                        zorder=2)
    for a, b in pairwise(flagged):
        ax.annotate("", xy=pos[b], xytext=pos[a], zorder=5,
                    arrowprops={"arrowstyle": "-|>", "color": "#ff5c5c", "lw": 1.4, "ls": "--",
                                "connectionstyle": "arc3,rad=0.25", "shrinkA": 6,
                                "shrinkB": 6})
    for vm, n in order.items():
        ax.scatter(*pos[vm], s=120, color=DARK_ORANGE, edgecolor="white", linewidth=1.2,
                   zorder=6)
        ax.text(pos[vm][0], pos[vm][1] + 0.22, str(n), ha="center", fontsize=8,
                color="white", fontweight="bold", zorder=7)

    ax.legend(handles=[
        Line2D([], [], color=DARK_EDGE, label="infrastructure link"),
        Line2D([], [], color=DARK_BLUE, lw=0, marker="s", label="network"),
        Line2D([], [], color=DARK_GREEN, lw=0, marker="o", label="healthy VM"),
        Line2D([], [], color=DARK_ORANGE, lw=0, marker="o", mec="white",
               label="flagged VM (event order)"),
        Line2D([], [], color=DARK_ORANGE, ls="--", label="shared storage pool"),
        Line2D([], [], color="#ff5c5c", ls="--", label="next flagged event"),
    ], loc="upper left", fontsize=8, labelcolor="#d0d3d8", facecolor="#1a1c20",
        edgecolor="#2c2f35", framealpha=1.0)
    # Square limits, so the picture keeps its size whatever the layout.
    reach = max(max(abs(c) for p in pos.values() for c in p), 1.0) * 1.12
    ax.set_xlim(-reach, reach)
    ax.set_ylim(-reach, reach)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    return fig
