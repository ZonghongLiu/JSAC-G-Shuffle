from __future__ import annotations

import math
import random
from typing import Any, Dict, Hashable, Iterable, List, Optional, Tuple, Union

import numpy as np

Node = Hashable
Adj = Dict[Node, List[Node]]


class EnergyGraphSampler:
    """Kawasaki dynamics sampler with TV, KL, or link-energy node costs."""

    def __init__(
        self,
        G: Union[Adj, Any],
        X: np.ndarray,
        y: np.ndarray,
        beta: float,
        metric: str = "TV",
        node_to_index: Optional[Dict[Node, int]] = None,
        rng: Optional[Union[random.Random, np.random.Generator]] = None,
        seed: Optional[int] = None,
    ):
        self.X = np.asarray(X)
        self.y_raw = np.asarray(y)
        self.n, self.d = self.X.shape
        if self.y_raw.shape[0] != self.n:
            raise ValueError("X and y must have the same number of rows.")
        self.beta = float(beta)

        metric = str(metric).upper()
        if metric not in {"TV", "KL", "LINK"}:
            raise ValueError("metric must be one of {'TV', 'KL', 'LINK'}.")
        self.metric = metric

        classes = np.unique(self.y_raw)
        self.classes_ = classes
        self.k = len(classes)
        self.enc_ = {c: i for i, c in enumerate(classes)}
        self.dec_ = {i: c for i, c in enumerate(classes)}
        self.y_enc = np.vectorize(self.enc_.get)(self.y_raw)

        self.adj = self._build_adj(G)
        self.nodes = list(self.adj.keys())
        self._ensure_undirected()

        if node_to_index is None:
            sorted_nodes = sorted(self.nodes)
            if len(sorted_nodes) != self.n:
                raise ValueError("Number of nodes must equal number of data rows.")
            self.node_to_index = {node: i for i, node in enumerate(sorted_nodes)}
        else:
            self.node_to_index = dict(node_to_index)

        self.data_at_node = dict(self.node_to_index)
        self.U = np.full(self.k, 1.0 / self.k, dtype=float)
        self.discordant_edges: set[Tuple[Node, Node]] = set()
        self._rebuild_discordant_edges()

        if seed is not None:
            self.py_rng = random.Random(seed)
            self.np_rng = np.random.default_rng(seed)
        else:
            self.py_rng = rng if isinstance(rng, random.Random) else random.Random()
            self.np_rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng()
        self.energy_trace: List[float] = []
        self.time_trace: List[int] = []

    def _build_adj(self, G: Union[Adj, Any]) -> Adj:
        if hasattr(G, "neighbors") and hasattr(G, "nodes"):
            adj = {u: list(G.neighbors(u)) for u in G.nodes()}
        elif isinstance(G, dict):
            adj = {u: list(neigh) for u, neigh in G.items()}
        else:
            raise ValueError("G must be a dict or a networkx.Graph.")
        for u in adj:
            if u in adj[u]:
                adj[u].remove(u)
        return adj

    def _ensure_undirected(self) -> None:
        for u, neigh in list(self.adj.items()):
            for v in neigh:
                if u not in self.adj.get(v, []):
                    self.adj.setdefault(v, []).append(u)

    def _edge_key(self, u: Node, v: Node) -> Tuple[Node, Node]:
        return (u, v) if u <= v else (v, u)

    def _y_at(self, node: Node) -> int:
        idx = self.data_at_node[node]
        return int(self.y_enc[idx])

    def _empirical_distribution(self, v: Node) -> np.ndarray:
        counts = np.zeros(self.k, dtype=float)
        counts[self._y_at(v)] += 1.0
        for u in self.adj[v]:
            counts[self._y_at(u)] += 1.0
        counts /= counts.sum()
        return counts

    @staticmethod
    def _tv_distance(p: np.ndarray, q: np.ndarray) -> float:
        return 0.5 * np.abs(p - q).sum()

    @staticmethod
    def _kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
        mask = p > 0
        return float(np.sum(p[mask] * (np.log(p[mask]) - np.log(q[mask]))))

    def _link_energy(self, v: Node) -> float:
        yv = self._y_at(v)
        return 0.5 * sum(1.0 if self._y_at(u) == yv else -1.0 for u in self.adj[v])

    def node_energy(self, v: Node) -> float:
        if self.metric == "TV":
            return float(self._tv_distance(self._empirical_distribution(v), self.U))
        if self.metric == "KL":
            return float(self._kl_divergence(self._empirical_distribution(v), self.U))
        if self.metric == "LINK":
            return float(self._link_energy(v))
        raise ValueError(f"Unknown metric {self.metric}")

    def total_energy(self) -> float:
        return sum(self.node_energy(v) for v in self.nodes)

    def _rebuild_discordant_edges(self) -> None:
        self.discordant_edges.clear()
        for u in self.nodes:
            yu = self._y_at(u)
            for v in self.adj[u]:
                if u <= v and yu != self._y_at(v):
                    self.discordant_edges.add(self._edge_key(u, v))

    def _update_discordant_around(self, nodes: Iterable[Node]) -> None:
        for a in nodes:
            ya = self._y_at(a)
            for b in self.adj[a]:
                e = self._edge_key(a, b)
                if ya != self._y_at(b):
                    self.discordant_edges.add(e)
                else:
                    self.discordant_edges.discard(e)

    def _affected_nodes(self, u: Node, v: Node) -> List[Node]:
        affected = {u, v}
        affected.update(self.adj[u])
        affected.update(self.adj[v])
        return list(affected)

    def _local_energy_sum(self, subset: List[Node]) -> float:
        return sum(self.node_energy(w) for w in subset)

    def _swap_data(self, u: Node, v: Node) -> None:
        self.data_at_node[u], self.data_at_node[v] = self.data_at_node[v], self.data_at_node[u]

    @staticmethod
    def _acceptance_probability(x: float) -> float:
        if x >= 0:
            return 1.0 / (1.0 + math.exp(-x))
        ex = math.exp(x)
        return ex / (1.0 + ex)

    def kawasaki_step(self) -> bool:
        if not self.discordant_edges:
            return False
        u, v = self.py_rng.choice(sorted(self.discordant_edges))
        subset = self._affected_nodes(u, v)
        before = self._local_energy_sum(subset)
        self._swap_data(u, v)
        after = self._local_energy_sum(subset)
        p_accept = self._acceptance_probability(self.beta * (before - after))
        accept = self.np_rng.random() < p_accept
        if accept:
            self._update_discordant_around({u, v})
            return True
        self._swap_data(u, v)
        return False

    def kawasaki_run(self, steps: int, record_every: int = 0) -> Dict[str, Any]:
        self.energy_trace = []
        self.time_trace = []
        current_energy = self.total_energy()
        self.energy_trace.append(current_energy)
        self.time_trace.append(0)

        accepted = 0
        tried = 0
        history = []
        for t in range(1, steps + 1):
            if not self.discordant_edges:
                break

            u, v = self.py_rng.choice(sorted(self.discordant_edges))
            subset = self._affected_nodes(u, v)
            before = self._local_energy_sum(subset)
            self._swap_data(u, v)
            after = self._local_energy_sum(subset)
            tried += 1

            p_accept = self._acceptance_probability(self.beta * (before - after))
            if self.np_rng.random() < p_accept:
                accepted += 1
                self._update_discordant_around({u, v})
                current_energy += after - before
            else:
                self._swap_data(u, v)

            self.energy_trace.append(current_energy)
            self.time_trace.append(t)
            if t % 200 == 0:
                print(
                    f"[shuffle] step {t}/{steps}, "
                    f"accepted={accepted}, tried={tried}, "
                    f"accept_rate={accepted / tried if tried else 0.0:.3f}, "
                    f"energy={current_energy:.6f}",
                    flush=True,
                )
            if record_every > 0 and t % record_every == 0:
                history.append({"t": t, "energy": current_energy, "accept_rate": accepted / tried})

        result = {
            "accepted": accepted,
            "tried": tried,
            "accept_rate": accepted / tried if tried else 0.0,
            "energy": current_energy,
        }
        if record_every > 0:
            result["history"] = history
        return result

    # Backward-compatible names from the notebook.
    KawasakiStep = kawasaki_step
    KawasakiRun = kawasaki_run

    def node_label_mapping(self) -> Dict[Node, Any]:
        return {node: self.y_raw[self.data_at_node[node]] for node in self.nodes}

    def adjacency_matrix(
        self,
        sparse: bool = False,
        node_order: Optional[List[Node]] = None,
        dtype=np.int8,
    ):
        nodes = list(node_order) if node_order is not None else list(self.nodes)
        n = len(nodes)
        idx = {node: i for i, node in enumerate(nodes)}
        if sparse:
            try:
                from scipy.sparse import coo_matrix
            except Exception as exc:
                raise ImportError("scipy required for sparse=True") from exc
            rows, cols = [], []
            for u in nodes:
                iu = idx[u]
                for v in self.adj[u]:
                    if v in idx:
                        iv = idx[v]
                        rows.append(iu)
                        cols.append(iv)
            data = np.ones(len(rows), dtype=dtype)
            mat = coo_matrix((data, (rows, cols)), shape=(n, n), dtype=dtype).tocsr()
            mat.setdiag(0)
            mat.eliminate_zeros()
            return mat, nodes

        mat = np.zeros((n, n), dtype=dtype)
        for u in nodes:
            iu = idx[u]
            for v in self.adj[u]:
                if v in idx:
                    iv = idx[v]
                    mat[iu, iv] = 1
                    mat[iv, iu] = 1
        np.fill_diagonal(mat, 0)
        return mat, nodes

    def plot_energy(self, ax=None, show: bool = True, title: Optional[str] = None, save_fig=None):
        from matplotlib import pyplot as plt

        if not self.energy_trace:
            raise RuntimeError("Run kawasaki_run() first.")
        if ax is None:
            plt.figure()
            ax = plt.gca()
        ax.plot(self.time_trace, self.energy_trace, linewidth=1.5)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Total Energy H")
        ax.set_title(title or f"Total Energy ({self.metric})")
        ax.grid(True, linestyle="--", alpha=0.5)
        if save_fig:
            plt.savefig(save_fig, format="pdf")
        if show:
            plt.show()
