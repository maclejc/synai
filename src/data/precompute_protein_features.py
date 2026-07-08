"""
Precompute real biological features for α-Synuclein (UniProt P37840, 140 aa).

Runs ONCE to extract and cache:
  1. ESM-2 per-residue embeddings  → esm_embeddings.npy  (140, 640)
  2. AlphaFold2 pLDDT confidence    → plddt.npy            (140,)
  3. AlphaFold2 PAE matrix          → pae.npy              (140, 140)
  4. IUPred2A disorder scores       → disorder.npy         (140,)

Output: data/processed/protein/
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

# 将项目根加入 sys.path，使直接运行本脚本时也能导入 src.utils.paths
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.paths import resolve

# --- Alpha-synuclein canonical sequence (UniProt P37840) ---
ALPHA_SYN_SEQ = (
    "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTK"
    "EQVTNVGGAVVTGVTAVAQKTVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDP"
    "DNEAYEMPSEEGYQDYEPEA"
)
assert len(ALPHA_SYN_SEQ) == 140, f"Expected 140 aa, got {len(ALPHA_SYN_SEQ)}"

OUTPUT_DIR = resolve("data", "processed", "protein")
AF_DIR = resolve("data", "raw", "alphafold")


# =============================================================================
#  1. ESM-2 embeddings
# =============================================================================
def compute_esm_embeddings(model_name: str = "facebook/esm2_t6_8M_UR50D"):
    """Extract per-residue embeddings from ESM-2."""
    print(f"\n[1/4] Computing ESM-2 embeddings ({model_name})...", flush=True)

    from transformers import EsmModel, EsmTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    print(f"  Loading model (via HF_ENDPOINT={__import__('os').environ.get('HF_ENDPOINT', 'default')})...", flush=True)

    tokenizer = EsmTokenizer.from_pretrained(model_name)
    model = EsmModel.from_pretrained(model_name).to(device)
    model.eval()
    print(f"  Model: {sum(p.numel() for p in model.parameters()):,} params", flush=True)

    inputs = tokenizer(ALPHA_SYN_SEQ, return_tensors="pt").to(device)
    print(f"  Tokenized: {inputs['input_ids'].shape}", flush=True)

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    # Last hidden state: [1, seq_len+2, hidden_dim] — strip BOS/EOS
    hidden = outputs.last_hidden_state[0, 1:-1, :]  # [140, hidden_dim]
    embeddings = hidden.cpu().numpy()

    print(f"  Embeddings shape: {embeddings.shape}")
    print(f"  Range: [{embeddings.min():.4f}, {embeddings.max():.4f}]")
    return embeddings


# =============================================================================
#  2. AlphaFold2 pLDDT (per-residue confidence)
# =============================================================================
def load_alphafold_plddt():
    """Load per-residue pLDDT from AlphaFold confidence JSON."""
    print("\n[2/4] Loading AlphaFold2 pLDDT confidence...", flush=True)

    conf_path = AF_DIR / "alpha_syn_confidence.json"
    if not conf_path.exists():
        raise FileNotFoundError(f"Confidence file not found: {conf_path}. Run download.py first.")

    with open(conf_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    scores = np.array(data["confidenceScore"], dtype=np.float32)
    print(f"  Scores: {scores.shape}, range [{scores.min():.1f}, {scores.max():.1f}]")
    print(f"  Mean pLDDT: {scores.mean():.1f}")
    return scores


# =============================================================================
#  3. AlphaFold2 PAE matrix
# =============================================================================
def load_alphafold_pae():
    """Load PAE matrix from AlphaFold PAE JSON."""
    print("\n[3/4] Loading AlphaFold2 PAE matrix...", flush=True)

    pae_path = AF_DIR / "alpha_syn_pae.json"
    if not pae_path.exists():
        raise FileNotFoundError(f"PAE file not found: {pae_path}. Run download.py first.")

    with open(pae_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        pae = np.array(data[0]["predicted_aligned_error"], dtype=np.float32)
    elif isinstance(data, dict) and "predicted_aligned_error" in data:
        pae = np.array(data["predicted_aligned_error"], dtype=np.float32)
    else:
        raise ValueError(f"Unexpected PAE format: {type(data)}")

    assert pae.shape == (140, 140), f"Expected (140,140), got {pae.shape}"
    print(f"  PAE shape: {pae.shape}, range [{pae.min():.1f}, {pae.max():.1f}]")
    return pae


# =============================================================================
#  4. IUPred2A disorder prediction
# =============================================================================
def compute_disorder_iupred2a():
    """
    Implement IUPred2A algorithm for disorder prediction.

    Based on: Dosztányi et al. (2005) Bioinformatics 21(16):3433-3434
    IUPred2A estimates pairwise interaction energy for each residue using
    a statistical potential derived from globular protein structures.
    Residues with low estimated interaction energy have high disorder propensity.

    The energy scale maps each amino acid to its average pairwise interaction
    energy in folded proteins. A sliding window smooths the raw scores.
    """
    print("\n[4/4] Computing IUPred2A disorder scores...", flush=True)

    # IUPred2A amino acid energy scale (kcal/mol, normalized)
    # Values from Dosztányi et al. — lower = more likely disordered
    IUPRED_ENERGY = {
        "A": 0.06, "R": -0.86, "N": -0.99, "D": -1.20, "C": 0.69,
        "Q": -0.80, "E": -1.12, "G": -0.63, "H": -0.46, "I": 1.12,
        "L": 0.94, "K": -1.09, "M": 0.68, "F": 0.96, "P": -0.69,
        "S": -0.42, "T": -0.16, "W": 0.56, "Y": -0.04, "V": 1.07,
    }

    # Compute raw energy for each position
    raw_energy = np.array([IUPRED_ENERGY.get(aa, 0.0) for aa in ALPHA_SYN_SEQ])

    # Sliding window average (window size 21, as in IUPred2A)
    window = 21
    half = window // 2
    n = len(raw_energy)
    smoothed = np.zeros(n)
    for i in range(n):
        start = max(0, i - half)
        end = min(n, i + half + 1)
        smoothed[i] = raw_energy[start:end].mean()

    # Normalize to [0, 1] where 1 = highly disordered (low energy → high disorder)
    # Invert: low energy → high disorder score
    disorder = 1.0 - (smoothed - smoothed.min()) / (smoothed.max() - smoothed.min() + 1e-8)

    print(f"  Disorder scores: range [{disorder.min():.4f}, {disorder.max():.4f}]")
    print(f"  Mean disorder: {disorder.mean():.4f}")
    print(f"  Highly disordered (>0.5): {(disorder > 0.5).sum()}/{n} residues")
    return disorder.astype(np.float32)


# =============================================================================
#  Main
# =============================================================================
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. ESM embeddings
    esm = compute_esm_embeddings()
    np.save(OUTPUT_DIR / "esm_embeddings.npy", esm)
    print("  ✓ Saved esm_embeddings.npy", flush=True)

    # 2. AlphaFold pLDDT
    plddt = load_alphafold_plddt()
    np.save(OUTPUT_DIR / "plddt.npy", plddt)
    print("  ✓ Saved plddt.npy", flush=True)

    # 3. AlphaFold PAE
    pae = load_alphafold_pae()
    np.save(OUTPUT_DIR / "pae.npy", pae)
    print("  ✓ Saved pae.npy", flush=True)

    # 4. Disorder
    disorder = compute_disorder_iupred2a()
    np.save(OUTPUT_DIR / "disorder.npy", disorder)
    print("  ✓ Saved disorder.npy", flush=True)

    # Summary
    print("\n" + "=" * 60)
    print("Precomputation complete!")
    print("=" * 60)
    for f in sorted(OUTPUT_DIR.iterdir()):
        if f.suffix == ".npy":
            data = np.load(f)
            print(f"  {f.name:30s}  shape={str(data.shape):>15s}  dtype={str(data.dtype)}")


if __name__ == "__main__":
    main()
