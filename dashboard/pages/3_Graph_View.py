"""Graph view: one test episode drawn as a graph, with what each model decided about it."""

import graphs
import streamlit as st
from common import AQUA, BLUE, NAVY, ORANGE, finding, header, kpi, section, setup, show

data = setup("Graph view")
header("Graph view",
       "How a group of flagged backups becomes a graph, and what the models decided about it")


@st.cache_resource(show_spinner="Reading the infrastructure graph...")
def infrastructure(folder: str):
    return graphs.load_infrastructure(data.folder)


@st.cache_data(show_spinner="Reading the flagged events...")
def episodes(folder: str):
    return graphs.load_episodes(data.folder)


needed = ["infrastructure_graph_edges.csv", "synthetic_backup_telemetry.csv"]
if not all((data.folder / f).is_file() for f in needed):
    st.error("Generator output not found. Run python run_generator.py first.")
    st.stop()
infra = infrastructure(str(data.folder))
events = episodes(str(data.folder))
test = data.predictions

left, middle, right = st.columns(3)
kind = left.radio("Episode type", ["Coordinated", "Coincidental"], horizontal=True)
pool = test[test["y"] == (1 if kind == "Coordinated" else 0)]
pattern = middle.selectbox("Pattern", sorted(pool["pattern"].dropna().unique()))
choices = sorted(pool.loc[pool["pattern"] == pattern, "episode_id"],
                 key=lambda e: int(e.rsplit("_", 1)[-1]))
# Start on the largest episode of the pattern, it shows the most.
size = events[events["episode_id"].isin(choices)].groupby("episode_id").size()
episode = right.selectbox("Episode (test part)", choices,
                          index=choices.index(size.idxmax()) if len(size) else 0)

row = test.set_index("episode_id").loc[episode]
these = events[events["episode_id"] == episode]
vms = list(these["vm"])
n_nets = len({infra.network_of[v] for v in vms})
n_pools = len({infra.pool(v) for v in vms})


def verdict(model: str) -> tuple[str, str, str]:
    score, flagged = row[f"score_{model}"], int(row[f"pred_{model}"])
    said = "Coordinated" if flagged else "Coincidental"
    right_call = flagged == int(row["y"])
    return said, f"score {score:.3f}, {'correct' if right_call else 'wrong'}", (
        AQUA if right_call else ORANGE)


k1, k2, k3, k4 = st.columns(4)
kpi(k1, "True label", kind, f"pattern: {pattern}", NAVY, size=22)
said, sub, colour = verdict(data.final)
kpi(k2, "Proposed GNN says", said, sub, colour, size=22)
if "score_random_forest" in test:
    said, sub, colour = verdict("random_forest")
    kpi(k3, "Random forest says", said, sub, colour, size=22)
kpi(k4, "Episode size", f"{len(vms)} VMs", f"{n_nets} network(s), {n_pools} storage pool(s)",
    BLUE, size=22)

section("The episode as the model sees it",
        "Networks on top, the flagged VMs in the order their backups were flagged, each "
        "backup image and its storage pool below. Red arrows follow time.")
# Small episodes go in a narrower column so they are not blown up to full width.
share = min(1.0, 0.3 + 0.11 * len(vms))
middle = st.columns([(1 - share) / 2 + 0.001, share, (1 - share) / 2 + 0.001])[1]
with middle:
    show(graphs.episode_graph(these, infra, f"{episode} ({pattern})"))

section("The infrastructure around it",
        "Every network the episode touches, with the VMs on it. Flagged VMs are orange and "
        "numbered in event order.")
left, right = st.columns([3, 2])
with left:
    show(graphs.infrastructure_view(these, infra))
with right:
    finding("<b>What to look for.</b> A coordinated campaign moves from VM to VM through a "
            "shared network or storage pool, a few minutes or hours apart.")
    finding("<b>Coincidental episodes</b> are spread over unrelated networks or over days. "
            "Look-alikes (a patch rollout on one network) are the hard case: same network, "
            "short window, but no hops through shared storage.")
    finding("<b>The temporal stream</b> reads the red arrows (order and gaps), the "
            "<b>spatial stream</b> reads the links between VMs, networks and storage, and the "
            "gate decides how much to trust each.")
