import torch
import torch.nn as nn

class LJModel(nn.Module):
    def __init__(self, init_sigma=3.0, init_epsilon=0.1, r_on=5.0, r_off=6.0):
        super().__init__()
        # 全局物理参数：一个 sigma 和一个 epsilon
        self.sigma = nn.Parameter(torch.tensor(init_sigma))
        self.epsilon = nn.Parameter(torch.tensor(init_epsilon))

        self.r_on = r_on
        self.r_off = r_off

    def forward(self, z, pos, batch_idx=None):
        n_atoms = pos.size(0)

        # 1. 原子对距离矩阵
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)
        dist_matrix = torch.sqrt(torch.sum(diff**2, dim=-1) + 1e-8)
        dist_matrix = torch.clamp(dist_matrix, min=0.8)

        # 2. 全局 sigma/epsilon，广播到原子对
        sig_ij = self.sigma
        eps_ij = self.epsilon

        # 3. Lennard-Jones 能量
        res = sig_ij / dist_matrix
        res6 = res**6
        res12 = res6**2
        energy_matrix = 4 * eps_ij * (res12 - res6)
        energy_matrix = torch.clamp(energy_matrix, max=1e4, min=-1e4)

        # 4. 掩码（排除对角线 & 不同 batch）
        diag_mask = ~torch.eye(n_atoms, device=pos.device, dtype=torch.bool)
        energy_matrix = energy_matrix * diag_mask
        if batch_idx is not None:
            mask = (batch_idx.unsqueeze(1) == batch_idx.unsqueeze(0))
            energy_matrix = energy_matrix * mask

        # 5. 分组求和
        atom_energies = 0.5 * torch.sum(energy_matrix, dim=1)
        if batch_idx is not None:
            num_batches = batch_idx.max().item() + 1
            mol_energies = torch.zeros(num_batches, device=pos.device)
            mol_energies.index_add_(0, batch_idx, atom_energies)
            return mol_energies
        else:
            return torch.sum(atom_energies).view(1)

