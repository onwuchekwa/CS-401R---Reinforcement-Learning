import torch

# --- 1. Installation & Import Check ---
# If the script runs past this line, the DLL error is fixed.
print(f"PyTorch Version: {torch.__version__}")

# --- 2. Force CPU Device ---
device = torch.device("cpu")
print(f"Using Device: {device}")

# --- 3. Functional Test ---
try:
    # Create a 3x3 tensor explicitly on the CPU
    x = torch.rand(3, 3, device=device)

    # Perform a basic calculation (Addition)
    z = x + 1

    print("\n--- Test Operation (Tensor + 1) ---")
    print(z)

    print("\nSUCCESS! PyTorch is successfully running on the CPU.")

except Exception as e:
    print(f"\nERROR: Something went wrong during the calculation.\n{e}")
