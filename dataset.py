import torch
import json
from torch.utils.data import Dataset

class MatPesDataset(Dataset):
    def __init__(self, data_path, ref_energy_path):
        with open(data_path, 'r') as f:
            self.main_data = json.load(f)
        with open(ref_energy_path, 'r') as f:
            self.ref_data = json.load(f)
        self.ids = list(self.main_data['coords'].keys())

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        tid = self.ids[idx]
        z = torch.tensor(self.main_data['atomic_number'][tid], dtype=torch.long)
        pos = torch.tensor(self.main_data['coords'][tid], dtype=torch.float32)
        true_f = torch.tensor(self.main_data['forces'][tid], dtype=torch.float32)
        raw_energy = self.main_data['energy'][tid]

        # --- 核心修改部分 ---
        # 使用 .get(key, 0.0) 来防止 KeyError
        # 如果 self.ref_data['energy'] 中没有对应的原子序数，则按 0.0 计算
        total_ref = 0.0
        ref_dict = self.ref_data.get('energy', {})
        
        for atom_z in z:
            z_str = str(int(atom_z))
            # 尝试获取参考能，如果没有则视为 0
            total_ref += ref_dict.get(z_str, 0.0)
            
        target_energy = torch.tensor([raw_energy - total_ref], dtype=torch.float32)
        # --------------------

        return {
            'z': z, 
            'pos': pos, 
            'energy': target_energy, 
            'forces': true_f
        }
