
from typing import Dict, Tuple
import networkx as nx

class SpatialGNN:
    def build_grid_graph(self, nx_z: int, ny_z: int) -> nx.Graph:
        return nx.grid_2d_graph(nx_z, ny_z)

    def smooth_yields(self, yields: Dict[Tuple[int, int], float], nx_z: int, ny_z: int, iters: int = 1) -> Dict[Tuple[int, int], float]:
        G = self.build_grid_graph(nx_z, ny_z)
        current = {k: float(v) for k, v in yields.items()}
        for _ in range(iters):
            new_vals = {}
            for node in G.nodes:
                neigh = list(G.neighbors(node)) + [node]
                vals = [current.get(n, 0.0) for n in neigh]
                new_vals[node] = float(sum(vals) / max(1, len(vals)))
            current = new_vals
        return current
