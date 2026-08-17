import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import argparse
import os

class ActuatorDataset(Dataset):
    def __init__(self, json_path, kp_proxy=9.0, kd_proxy=0.8):
        """
        Loads the (q_des, q_act, dq_act) tuples.
        Since we lack hardware torque sensors, we define `torque_demand` as the 
        proxy torque required to achieve the observed real-world acceleration, 
        OR we can just map to the theoretical PD demand to capture friction/lag boundaries.
        """
        with open(json_path, 'r') as f:
            data = json.load(f)

        # CRITICAL: q_act is offset-corrected in the JSON (neutral_offsets subtracted).
        # q_des is stored in raw absolute space. We MUST subtract the same offsets from
        # q_des so both arrays are in the same zero-referenced coordinate frame.
        # Without this, q_err = q_des - q_act contains a systematic ~0.41 rad hip bias.
        offsets = np.array(data['neutral_offsets'])  # (12,) — physical rest positions

        q_des  = np.array(data['q_des']) - offsets   # (T, 12) — now offset-corrected
        q_act  = np.array(data['q_act'])              # (T, 12) — already corrected
        dq_act = np.array(data['dq_act'])             # (T, 12)

        # Flatten: (T, 12) -> (T*12,) — treat every joint/timestep as independent sample
        q_des  = q_des.flatten()
        q_act  = q_act.flatten()
        dq_act = dq_act.flatten()

        # Input features: [q_err, dq_act]
        q_err = q_des - q_act
        
        self.X = np.stack((q_err, dq_act), axis=1)
        
        # Target: torque_demand. 
        # Without a torque sensor, we approximate the "effective" torque that the 
        # servo applied to achieve this state. 
        # A common proxy when using ActuatorNet in Isaac Lab without HW torque is:
        # tau_proxy = kp * q_err - kd * dq_act (capped by servo max torque 2.94 Nm)
        tau_proxy = kp_proxy * q_err - kd_proxy * dq_act
        tau_proxy = np.clip(tau_proxy, -2.94, 2.94)
        
        self.Y = tau_proxy.reshape(-1, 1)
        
        # Convert to float32 tensors
        self.X = torch.FloatTensor(self.X)
        self.Y = torch.FloatTensor(self.Y)
        
        print(f"Loaded dataset: {len(self.X)} samples.")
        print(f"X shape: {self.X.shape}, Y shape: {self.Y.shape}")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

class ActuatorNet(nn.Module):
    def __init__(self):
        super(ActuatorNet, self).__init__()
        # 3-layer MLP: 64 neurons, softsign activation (as per CASE 2025 paper)
        self.net = nn.Sequential(
            nn.Linear(2, 64),
            nn.Softsign(),
            nn.Linear(64, 64),
            nn.Softsign(),
            nn.Linear(64, 64),
            nn.Softsign(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)

def train():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str,
        default='/home/chaitanya/rospug-cpg-rl/actuator_data/final_dataset/actuator_dataset.json')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--save_path', type=str, default='actuator_net.pt')
    args = parser.parse_args()

    dataset = ActuatorDataset(args.data)
    
    # 80-20 train-val split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ActuatorNet().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    print(f"Training on {device}...")
    
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * batch_x.size(0)
            
        train_loss /= len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                preds = model(batch_x)
                val_loss += criterion(preds, batch_y).item() * batch_x.size(0)
        val_loss /= len(val_loader.dataset)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{args.epochs}] | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

    # Export to TorchScript for Isaac Lab ActuatorNet compatibility
    model.eval()
    example_input = torch.zeros(1, 2).to(device)
    traced_script_module = torch.jit.trace(model, example_input)
    traced_script_module.save(args.save_path)
    print(f"\nModel exported to TorchScript: {args.save_path}")
    print("This .pt file can be loaded directly into Isaac Lab's ActuatorNetMLPCfg.")

if __name__ == '__main__':
    train()
