import os
import glob
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
import wandb

# =========================================================
#                 CONFIGURATION
# =========================================================
DATA_FOLDER = "/home/alex/Downloads/Magnets/simdata_dist"
GENERATED_PLOTS_FOLDER = "/home/alex/Downloads/Magnets/simdata_dist_prediction_plot"
TRAIN_TEST_SPLIT_LOG = "split_log_simdata_dist.txt"
MODEL_SAVE_PATH = "curve_model_simdata_dist.pth"
STAGES = [100, 50, 20, 10]  # number of points to sample during training
MAG = 1000  # scaling factor for data
os.makedirs(GENERATED_PLOTS_FOLDER, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =========================================================
#                 DATASET
# =========================================================

class CurveDataset(Dataset):
    def __init__(self, folder, file_list=None, stages = [200, 150, 100, 50, 20]):
        all_files = glob.glob(os.path.join(folder, "*.txt"))
        self.files = all_files if file_list is None else file_list
        self.split_files_class = [[float(a) for a in os.path.basename(f)[:-4].split("_")[1:]] for f in self.files]
        for i in range(len(self.split_files_class)):
            self.split_files_class[i][0] = self.split_files_class[i][0] / MAG
            self.split_files_class[i][1] = self.split_files_class[i][1] / MAG
        self.stages = stages
        self.stage = 0

    def setStage(self, stage):
        self.stage = stage

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = np.loadtxt(self.files[idx])
        data_idx = np.random.choice(len(data), self.stages[self.stage], replace=False)
        data_idx.sort()    
        
        try:
            y = data[:, 0].astype(np.float32)
            x = data[:, 1].astype(np.float32)
        except Exception as e:
            y = data[:].astype(np.float32)
            x = np.linspace(-200, 200, len(y)).astype(np.float32)

        seq = np.stack([x[data_idx], y[data_idx]], axis=1)
        return (
            torch.tensor(seq),
            torch.tensor(x),
            torch.tensor(y),
            torch.tensor(self.split_files_class[idx], dtype=torch.float32),
            self.files[idx]
        )

class StagedDataLoader(DataLoader):
    def __init__(self, dataset, **kwargs):
        super().__init__(dataset, **kwargs)
        self.current_stage = 0

    def setStage(self, stage):
        self.current_stage = stage
        self.dataset.setStage(stage)

def pad_collate(batch):
    seqs, xs, ys, classes,filenames = zip(*batch)

    lengths = [len(s) for s in seqs]
    max_len = max(lengths)

    padded = torch.zeros(len(batch), max_len, 2)
    for i, s in enumerate(seqs):
        padded[i, :len(s)] = s

    return padded, torch.tensor(lengths), torch.stack(xs), torch.stack(ys), torch.stack(classes), filenames

# =========================================================
#                 MODELS
# =========================================================

class EncoderLSTM(nn.Module):
    """Encodes an entire curve into a hidden state"""
    def __init__(self, input_dim=2, hidden_dim=128, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)

    def forward(self, seq, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            seq, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h, c) = self.lstm(packed)
        return h[-1]  # final layer hidden state

class EncoderParams(nn.Module):
    """Encodes an entire curve into a hidden state"""
    def __init__(self, input_dim=3, hidden_dim=128, num_layers=4):
        super().__init__()
        self.layers = nn.ModuleList()
        for x in range(num_layers):
            in_d = input_dim if x == 0 else hidden_dim // pow(2, num_layers - x)
            out_d = hidden_dim // pow(2, num_layers - (x + 1))
            self.layers.append(nn.Linear(in_d, out_d))

    def forward(self, params):
        for layer in self.layers:
            params = layer(params)
        return params


class DecoderLSTM(nn.Module):
    """Predicts Y for each X, based on the encoded curve state"""
    def __init__(self, hidden_dim=128, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1 + hidden_dim,
                            hidden_size=hidden_dim,
                            num_layers=num_layers,
                            batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, encoded_state):
        batch, N = x.shape

        # expand encoded state
        # encoded_state = torch.zeros_like(encoded_state)
        h_in = encoded_state.unsqueeze(1).expand(batch, N, encoded_state.size(1))

        # input to LSTM is [x, encoded_state]
        lstm_input = torch.cat([x.unsqueeze(-1), h_in], dim=-1)

        lstm_output, _ = self.lstm(lstm_input)
        y_pred = self.fc(lstm_output).squeeze(-1)
        return y_pred

# =========================================================
#                 TRAINING
# =========================================================

def train_model(train_loader, test_loader, epochs=160, lr=1e-4):
    epochs_per_stage = epochs // len(STAGES)

    encoder = EncoderLSTM().to(device)
    encoder_params = EncoderParams().to(device)
    decoder = DecoderLSTM().to(device)

    params = list(encoder.parameters()) + list(decoder.parameters())
    optim = torch.optim.Adam(params, lr=lr)
    # optim = torch.optim.SGD(params, lr=lr)
    loss_fn = nn.MSELoss()
    loss_fn2 = lambda pred, target: torch.mean(torch.abs(pred - target))
    loss_fn3 = lambda pred, target: torch.mean(torch.abs(pred - target) / (torch.abs(target) + 1e-6))

    wandb.init(project="Magnets", config={"lr": lr, "epochs": epochs})
    wandb.watch(encoder)
    wandb.watch(encoder_params)
    wandb.watch(decoder)

    for epoch in range(1, epochs + 1):
        if epoch % epochs_per_stage == 1:
            stage_idx = (epoch - 1) // epochs_per_stage
            train_loader.setStage(stage_idx)
            test_loader.setStage(stage_idx)
            print(f"\n--- Stage {stage_idx + 1}/{len(STAGES)}: Using {STAGES[stage_idx]} points ---\n")

        encoder.train()
        encoder_params.train()
        decoder.train()
        train_loss = 0.0
        train_loss2 = 0.0
        train_loss3 = 0.0
        total = 0
        for seq, lengths, dec_x, dec_y, classes, _ in train_loader:
            total += 1
            seq = seq.to(device)
            dec_x = dec_x.to(device)
            dec_y = dec_y.to(device)
            classes = classes.to(device)

            optim.zero_grad()
            # encoded_state = encoder(seq, lengths)
            encoded_state = encoder_params(classes)
            pred_y = decoder(dec_x, encoded_state)

            loss = loss_fn(pred_y.detach(), dec_y.detach())
            loss2 = loss_fn2(pred_y, dec_y)
            loss3 = loss_fn3(pred_y.detach(), dec_y.detach())
            loss2.backward()
            optim.step()

            train_loss += loss.item()
            train_loss2 += loss2.item()
            train_loss3 += loss3.item()

        train_loss /= total
        train_loss2 /= total
        train_loss3 /= total

        # ---- VALIDATION ----
        encoder.eval()
        encoder_params.eval()
        decoder.eval()
        test_loss = 0.0
        test_loss2 = 0.0
        test_loss3 = 0.0

        with torch.no_grad():
            total = 0
            for seq, lengths, dec_x, dec_y, classes, _ in test_loader:
                total += 1
                seq = seq.to(device)
                dec_x = dec_x.to(device)
                dec_y = dec_y.to(device)
                classes = classes.to(device)

                # enc = encoder(seq, lengths)
                enc = encoder_params(classes)
                pred_y = decoder(dec_x, enc)
                test_loss += loss_fn(pred_y, dec_y).item()
                test_loss2 += loss_fn2(pred_y.detach(), dec_y.detach()).item()
                test_loss3 += loss_fn3(pred_y.detach(), dec_y.detach()).item()

            test_loss /= total
            test_loss2 /= total
            test_loss3 /= total

        wandb.log({"train_mse": train_loss, "test_mse": test_loss,
                    "train_absolute": train_loss2, "test_absolute": test_loss2,
                    "train_relative": train_loss3, "test_relative": test_loss3})

        print(f"Epoch {epoch} | Train: {train_loss:.4f} | Test: {test_loss:.4f} | Abs: {test_loss2:.4f} | Rel: {test_loss3:.4f}")

    # save model
    torch.save({"encoder": encoder.state_dict(),
                "encoder_params": encoder_params.state_dict(),
                "decoder": decoder.state_dict()},
               MODEL_SAVE_PATH)

    wandb.save(MODEL_SAVE_PATH)
    print("Saved:", MODEL_SAVE_PATH)

    return encoder, encoder_params, decoder


# =========================================================
#                 GENERATION
# =========================================================

def generate_plots(model_encoder, model_encoder_params, model_decoder, test_dataset):
    model_encoder.eval()
    model_encoder_params.eval()
    model_decoder.eval()
    loss_fn = nn.MSELoss()
    loss_fn2 = lambda pred, target: torch.max(torch.abs(pred - target))
    loss_fn3 = lambda pred, target: torch.max(torch.abs(pred - target) / (torch.abs(target) + 1e-6))

    for seq, lengths, dec_x, dec_y, classes, filename in StagedDataLoader(test_dataset, batch_size=1, shuffle=False, collate_fn=pad_collate):
        
        seq = seq.to(device)
        length = torch.tensor([seq.shape[1]])

        # encode curve
        with torch.no_grad():
            # hidden = model_encoder(seq, length)
            hidden = model_encoder_params(classes.to(device))

        data = np.loadtxt(filename[0])
        if len(data.shape) == 1:
            x_orig = torch.tensor(np.linspace(-200, 200, len(data)), dtype=torch.float32).unsqueeze(0).to(device)
            y_orig = data[:]
        else:
            x_orig = torch.tensor(data[:, 1], dtype=torch.float32).unsqueeze(0).to(device)
            y_orig = data[:, 0]

        with torch.no_grad():
            y_pred = model_decoder(x_orig, hidden).cpu().numpy()[0]
        
        error = loss_fn(torch.tensor(y_pred), torch.tensor(y_orig)).item()

        # plot
        plt.figure(figsize=(8, 6))
        if len(data.shape) == 1:
            plt.plot(x_orig.cpu().numpy()[0], y_orig, label="Original")
            plt.plot(x_orig.cpu().numpy()[0], y_pred, label="Predicted")
        else:
            plt.plot(data[:, 1], y_orig, label="Original")
            plt.plot(data[:, 1], y_pred, label="Predicted")
        plt.legend()
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.title(os.path.basename(filename[0]))

        out_path = os.path.join(
            GENERATED_PLOTS_FOLDER,
            os.path.basename(filename[0]).replace(".txt", "_" + f"{error:.3f}" +"_generated.png")
        )
        plt.savefig(out_path, dpi=300)
        plt.close()

        wandb.log({
            "generated_plot": wandb.Image(out_path)
        })

        print("Generated:", out_path)

# =========================================================
#                 MAIN PIPELINE
# =========================================================

if __name__ == "__main__":
    # Load & split
    all_files = glob.glob(os.path.join(DATA_FOLDER, "*.txt"))
    N = len(all_files)
    test_size = max(1, int(0.2 * N))

    train_files = all_files[:-test_size]
    test_files = all_files[-test_size:]

    # Save split log
    with open(TRAIN_TEST_SPLIT_LOG, "w") as f:
        f.write("TRAIN FILES:\n")
        for t in train_files:
            f.write(t + "\n")
        f.write("\nTEST FILES:\n")
        for t in test_files:
            f.write(t + "\n")

    print("Saved split log:", TRAIN_TEST_SPLIT_LOG)

    # dataset & loaders
    train_dataset = CurveDataset(DATA_FOLDER, train_files, stages=STAGES)
    test_dataset = CurveDataset(DATA_FOLDER, test_files, stages=STAGES)

    train_loader = StagedDataLoader(train_dataset, batch_size=4, shuffle=True, collate_fn=pad_collate)
    test_loader = StagedDataLoader(test_dataset, batch_size=4, shuffle=False, collate_fn=pad_collate)

    # train
    encoder, encoder_params, decoder = train_model(train_loader, test_loader)

    # inference & plot generation
    generate_plots(encoder, encoder_params, decoder, test_dataset)

    print("\nAll done!")