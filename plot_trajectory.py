import os
import numpy as np
import matplotlib.pyplot as plt
import torch 

# ==== USER SETTINGS ====
input_folder = "/home/alex/Downloads/Magnets/simdata_dist"
output_folder = "/home/alex/Downloads/Magnets/simdata_dist_plots"
# ========================

# Create output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# Get all .txt files in the folder
txt_files = [f for f in os.listdir(input_folder) if f.lower().endswith(".txt")]

print(f"Found {len(txt_files)} txt files")

for file in txt_files:
    path = os.path.join(input_folder, file)

    # Load two-column data, flexible number of rows
    try:
        data = np.loadtxt(path)
    except Exception as e:
        print(f"Could not read {file}: {e}")
        continue

    # Expecting two columns: Y and X
    try:
        ln = len(data[:, 0])
        y = data[:, 0]
        x = data[:, 1]
    except Exception as e:
        ln = len(data)
        y = data[:]
        x = torch.linspace(-200, 200, ln).numpy()

    # Create figure
    plt.figure(figsize=(8, 6))
    plt.plot(x, y, linewidth=2)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title(f"Plot for {file}")

    # Auto-fit axes to data (matplotlib does this by default)
    plt.tight_layout()

    # Save plot
    output_path = os.path.join(output_folder, file.replace(".txt", ".png"))
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved: {output_path}")

print("All plots generated!")