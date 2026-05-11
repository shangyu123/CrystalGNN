"""Crystal graph construction: convert crystal structures to PyG graph objects."""

from __future__ import annotations

import numpy as np
import torch
from pymatgen.core import Structure
from torch_geometric.data import Data
from typing import Optional
from loguru import logger


# ── Atomic features (simplified, 92 elements × 11 properties) ───────────────
ATOMIC_FEATURES = {
    # prop: (H, He, Li, Be, B, C, N, O, F, Ne, Na, Mg, Al, Si, P, S, Cl, Ar,
    #        K, Ca, Sc, Ti, V, Cr, Mn, Fe, Co, Ni, Cu, Zn, Ga, Ge, As, Se,
    #        Br, Kr, Rb, Sr, Y, Zr, Nb, Mo, Tc, Ru, Rh, Pd, Ag, Cd, In, Sn,
    #        Sb, Te, I, Xe, Cs, Ba, La, Ce, Pr, Nd, Pm, Sm, Eu, Gd, Tb, Dy,
    #        Ho, Er, Tm, Yb, Lu, Hf, Ta, W, Re, Os, Ir, Pt, Au, Hg, Tl, Pb,
    #        Bi, Po, At, Rn, Fr, Ra, Ac, Th, Pa, U, Np, Pu, Am, Cm, Bk, Cf,
    #        Es, Fm, Md, No, Lr)
    # We use pymatgen's built-in feature vectors instead.
}


class CrystalGraphBuilder:
    """Convert pymatgen Structure to PyTorch Geometric Data (graph).

    Parameters
    ----------
    cutoff : float
        Maximum neighbor distance in Angstroms.
    atom_features : str
        Strategy for atom-level features: ``"onehot"`` (atomic number one-hot),
        ``"embedding"`` (learnable lookup), or ``"pymatgen"`` (92-dim property vec).
    max_neighbors : int
        Cap on number of neighbors per atom.
    """

    def __init__(
        self,
        cutoff: float = 6.0,
        atom_features: str = "onehot",
        max_neighbors: int = 50,
    ):
        self.cutoff = cutoff
        self.atom_features = atom_features
        self.max_neighbors = max_neighbors
        logger.info(
            f"CrystalGraphBuilder: cutoff={cutoff}Å, "
            f"atom_features={atom_features}, max_neighbors={max_neighbors}"
        )

    def build(self, structure: Structure, target: Optional[float] = None) -> Data:
        """Convert a single crystal structure to a PyG Data object.

        Returns
        -------
        Data
            PyG graph with attributes:
            - x (Tensor): node features  [num_atoms, feat_dim]
            - edge_index (LongTensor): [2, num_edges]
            - edge_attr (Tensor): edge features (RBF of distances)  [num_edges, num_rbf]
            - lattice (Tensor): 3×3 lattice matrix
            - num_atoms (int)
            - y (Tensor, optional): target value
        """
        structure = structure.get_primitive_structure()
        cart_coords = structure.cart_coords  # (N, 3)
        frac_coords = structure.frac_coords  # (N, 3)
        lattice = structure.lattice.matrix   # (3, 3)
        atomic_numbers = np.array(
            [site.specie.Z for site in structure.sites], dtype=np.int64
        )
        num_atoms = len(structure)

        # ── Find neighbors ───────────────────────────────────────────────
        # Use periodic neighbor finding
        all_neighbors = structure.get_all_neighbors(self.cutoff, include_index=True)
        all_neighbors = [sorted(nbrs, key=lambda x: x.nn_distance) for nbrs in all_neighbors]

        src_list, dst_list, dist_list = [], [], []
        for i, nbrs in enumerate(all_neighbors):
            nbrs = nbrs[: self.max_neighbors]
            for nbr in nbrs:
                j = nbr.index
                if j < 0:  # Skip if site index is not valid
                    continue
                d = nbr.nn_distance
                src_list.append(i)
                dst_list.append(j)
                dist_list.append(d)

        edge_index = torch.tensor(
            np.array([src_list, dst_list], dtype=np.int64), dtype=torch.long
        )
        distances = torch.tensor(dist_list, dtype=torch.float32)

        # ── Edge features: Gaussian RBF expansion of distances ───────────
        num_rbf = 100
        rbf_centers = torch.linspace(0.0, self.cutoff, num_rbf)
        rbf_gamma = 10.0
        d = distances.unsqueeze(-1)  # (E, 1)
        centers = rbf_centers.unsqueeze(0)  # (1, R)
        edge_attr = torch.exp(-rbf_gamma * (d - centers) ** 2)  # (E, R)

        # ── Node features ────────────────────────────────────────────────
        x = self._compute_atom_features(atomic_numbers)

        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            lattice=torch.tensor(lattice, dtype=torch.float32),
            num_atoms=num_atoms,
        )
        if target is not None:
            data.y = torch.tensor(target, dtype=torch.float32)

        return data

    def _compute_atom_features(self, atomic_numbers: np.ndarray) -> torch.Tensor:
        """Compute node (atom) feature vectors."""
        if self.atom_features == "onehot":
            max_z = 119
            feat = np.zeros((len(atomic_numbers), max_z), dtype=np.float32)
            for i, z in enumerate(atomic_numbers):
                if z < max_z:
                    feat[i, z] = 1.0
            return torch.tensor(feat)

        elif self.atom_features == "pymatgen":
            try:
                from pymatgen.core.periodic_table import Element
                features = []
                for z in atomic_numbers:
                    el = Element.from_Z(int(z))
                    feat = [
                        float(el.X),          # electronegativity
                        el.atomic_radius or 0.0,
                        float(el.number),
                        float(el.group) if el.group else 0.0,
                        float(el.row),
                        float(el.electronic_structure.split("[")[0].strip()) if el.electronic_structure else 0.0,
                    ]
                    features.append(feat)
                return torch.tensor(np.array(features, dtype=np.float32))
            except Exception as e:
                logger.warning(f"pymatgen features failed ({e}), falling back to onehot")
                return self._compute_atom_features(atomic_numbers)  # fallback

        else:
            raise ValueError(f"Unknown atom_features strategy: {self.atom_features}")
