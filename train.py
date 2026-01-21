import os
import yaml
import wandb
import torch
from torch.utils.data import DataLoader

# =========================
# 自定义模块
# =========================
from dataset import MatPesDataset
from models import LJModel


# =========================
# 1. collate_fn
# =========================
def collate_for_batching(batch_list):
    z_list, pos_list, energy_list, forces_list, batch_indices = [], [], [], [], []
    for i, batch in enumerate(batch_list):
        z_list.append(batch["z"])
        pos_list.append(batch["pos"])
        energy_list.append(batch["energy"])
        forces_list.append(batch["forces"])
        batch_indices.append(
            torch.full((len(batch["z"]),), i, dtype=torch.long)
        )

    return {
        "z": torch.cat(z_list, dim=0),
        "pos": torch.cat(pos_list, dim=0),
        "energy": torch.cat(energy_list, dim=0),
        "forces": torch.cat(forces_list, dim=0),
        "batch": torch.cat(batch_indices, dim=0),
    }


# =========================
# 2. Trainer
# =========================
class LJTrainer:
    def __init__(self, model, optimizer, cfg, device):
        self.model = model
        self.optimizer = optimizer
        self.cfg = cfg
        self.device = device
        self.current_epoch = 0

    # -------- train --------
    def train_one_epoch(self, loader):
        self.model.train()
        e_sum, f_sum = 0.0, 0.0

        for batch in loader:
            z = batch["z"].to(self.device)
            pos = batch["pos"].to(self.device).requires_grad_(True)
            batch_map = batch["batch"].to(self.device)
            true_e = batch["energy"].to(self.device)
            true_f = batch["forces"].to(self.device)

            pred_e = self.model(z, pos, batch_idx=batch_map)
            grad = torch.autograd.grad(pred_e.sum(), pos, create_graph=True)[0]
            pred_f = -grad

            mae_e = torch.nn.functional.l1_loss(
                pred_e, true_e.view(-1)
            )
            mae_f = torch.nn.functional.l1_loss(
                pred_f, true_f
            )

            loss = (
                self.cfg["training"]["energy_weight"] * mae_e
                + self.cfg["training"]["force_weight"] * mae_f
            )

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.cfg["training"].get("grad_clip", 1.0),
            )
            self.optimizer.step()

            wandb.log(
                {
                    "train/mae_energy": mae_e.item(),
                    "train/mae_forces": mae_f.item(),
                }
            )

            e_sum += mae_e.item()
            f_sum += mae_f.item()

        return e_sum / len(loader), f_sum / len(loader)

    # -------- validate / test --------
    def evaluate(self, loader, split="val"):
        self.model.eval()
        e_sum, f_sum = 0.0, 0.0

        with torch.set_grad_enabled(True):
            for batch in loader:
                z = batch["z"].to(self.device)
                pos = batch["pos"].to(self.device).requires_grad_(True)
                batch_map = batch["batch"].to(self.device)
                true_e = batch["energy"].to(self.device)
                true_f = batch["forces"].to(self.device)

                pred_e = self.model(z, pos, batch_idx=batch_map)
                grad = torch.autograd.grad(pred_e.sum(), pos)[0]
                pred_f = -grad

                e_sum += torch.nn.functional.l1_loss(
                    pred_e, true_e.view(-1)
                ).item()
                f_sum += torch.nn.functional.l1_loss(
                    pred_f, true_f
                ).item()

        avg_e = e_sum / len(loader)
        avg_f = f_sum / len(loader)

        wandb.log(
            {
                f"{split}/mae_energy": avg_e,
                f"{split}/mae_forces": avg_f,
                f"{split}/epoch": self.current_epoch,
            }
        )

        print(
            f"[{split.upper()}] "
            f"E-MAE: {avg_e:.6f} | "
            f"F-MAE: {avg_f:.6f}"
        )

        return avg_e, avg_f


# =========================
# 3. main
# =========================
def main():
    # ---- config ----
    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    wandb.init(
        project=cfg["training"]["wandb_project"],
        name=cfg["training"]["wandb_name"],
        config=cfg,
    )

    device = torch.device(
        cfg["training"].get("device", "cuda")
        if torch.cuda.is_available()
        else "cpu"
    )

    # ---- datasets ----
    train_ds = MatPesDataset(
        cfg["data"]["train_path"],
        cfg["data"]["ref_energy_path"],
    )
    val_ds = MatPesDataset(
        cfg["data"]["val_path"],
        cfg["data"]["ref_energy_path"],
    )
    test_ds = MatPesDataset(
        cfg["data"]["test_path"],
        cfg["data"]["ref_energy_path"],
    )

    loader_args = {
        "batch_size": cfg["training"]["batch_size"],
        "collate_fn": collate_for_batching,
    }

    train_loader = DataLoader(train_ds, shuffle=True, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_args)

    # ---- model ----
    model = LJModel(
        init_sigma=cfg["model"]["init_sigma"],
        init_epsilon=cfg["model"]["init_epsilon"],
        r_on=cfg["model"].get("r_on", 5.0),
        r_off=cfg["model"].get("r_off", 6.0),
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["training"]["lr"],
    )

    trainer = LJTrainer(model, optimizer, cfg, device)

    # ---- training loop ----
    os.makedirs("checkpoints", exist_ok=True)
    best_val = float("inf")
    best_ckpt = "checkpoints/best.ckpt"

    for epoch in range(cfg["training"]["epochs"]):
        trainer.current_epoch = epoch

        tr_e, tr_f = trainer.train_one_epoch(train_loader)
        val_e, val_f = trainer.evaluate(val_loader, split="val")

        if val_e < best_val:
            best_val = val_e
            torch.save(model.state_dict(), best_ckpt)

        print(
            f"Epoch {epoch:04d} | "
            f"Train E: {tr_e:.6f} | "
            f"Val E: {val_e:.6f}"
        )

    # ---- final test ----
    print("\n===== FINAL TEST =====")
    model.load_state_dict(torch.load(best_ckpt))
    trainer.evaluate(test_loader, split="test")

    wandb.finish()


if __name__ == "__main__":
    main()

