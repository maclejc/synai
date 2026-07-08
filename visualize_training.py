"""
Visualize training results.
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['font.size'] = 11

# Load training logs
logs = []
with open('results/logs/bbb_predictor.jsonl', 'r') as f:
    for line in f:
        logs.append(json.loads(line))

df = pd.DataFrame(logs)

# Create figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Loss curves
ax = axes[0, 0]
ax.plot(df['epoch'], df['train_loss'], label='Train Loss', linewidth=2, alpha=0.8)
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.set_title('Training Loss Curve')
ax.legend()
ax.grid(alpha=0.3)

# 2. AUROC curve
ax = axes[0, 1]
ax.plot(df['epoch'], df['test_AUROC'], label='Test AUROC', color='green', linewidth=2)
ax.axhline(y=0.85, color='r', linestyle='--', label='Target (0.85)', alpha=0.5)
ax.axhline(y=df['test_AUROC'].max(), color='orange', linestyle='--',
           label=f'Best ({df["test_AUROC"].max():.4f})', alpha=0.5)
ax.set_xlabel('Epoch')
ax.set_ylabel('AUROC')
ax.set_title('Test AUROC Over Training')
ax.legend()
ax.grid(alpha=0.3)
ax.set_ylim([0.8, 1.0])

# 3. AUPRC curve
ax = axes[1, 0]
ax.plot(df['epoch'], df['test_AUPRC'], label='Test AUPRC', color='purple', linewidth=2)
ax.axhline(y=0.75, color='r', linestyle='--', label='Target (0.75)', alpha=0.5)
ax.axhline(y=df['test_AUPRC'].max(), color='orange', linestyle='--',
           label=f'Best ({df["test_AUPRC"].max():.4f})', alpha=0.5)
ax.set_xlabel('Epoch')
ax.set_ylabel('AUPRC')
ax.set_title('Test AUPRC Over Training')
ax.legend()
ax.grid(alpha=0.3)
ax.set_ylim([0.85, 0.98])

# 4. Enrichment Factors
ax = axes[1, 1]
ax.plot(df['epoch'], df['test_EF@1%'], label='EF@1%', linewidth=2)
ax.plot(df['epoch'], df['test_EF@5%'], label='EF@5%', linewidth=2)
ax.plot(df['epoch'], df['test_EF@10%'], label='EF@10%', linewidth=2)
ax.set_xlabel('Epoch')
ax.set_ylabel('Enrichment Factor')
ax.set_title('Enrichment Factors Over Training')
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('results/figures/bbb_training_curves.png', dpi=300, bbox_inches='tight')
print("✓ Saved: results/figures/bbb_training_curves.png")

# Print summary statistics
print("\n" + "=" * 60)
print("Training Summary Statistics")
print("=" * 60)
print(f"Total epochs trained: {len(df)}")
print(f"Best epoch: {df.loc[df['test_AUROC'].idxmax(), 'epoch']}")
print(f"\nFinal Results (Epoch {df.iloc[-1]['epoch']}):")
print(f"  Train Loss:  {df.iloc[-1]['train_loss']:.4f}")
print(f"  Test AUROC:  {df.iloc[-1]['test_AUROC']:.4f}")
print(f"  Test AUPRC:  {df.iloc[-1]['test_AUPRC']:.4f}")
print(f"  Test EF@1%:  {df.iloc[-1]['test_EF@1%']:.2f}")

print(f"\nBest Results:")
print(f"  Best AUROC:  {df['test_AUROC'].max():.4f} (Epoch {df.loc[df['test_AUROC'].idxmax(), 'epoch']})")
print(f"  Best AUPRC:  {df['test_AUPRC'].max():.4f} (Epoch {df.loc[df['test_AUPRC'].idxmax(), 'epoch']})")

print(f"\nImprovement Over Training:")
print(f"  AUROC: {df['test_AUROC'].iloc[0]:.4f} → {df['test_AUROC'].max():.4f} (+{(df['test_AUROC'].max()-df['test_AUROC'].iloc[0])*100:.1f}%)")
print(f"  AUPRC: {df['test_AUPRC'].iloc[0]:.4f} → {df['test_AUPRC'].max():.4f} (+{(df['test_AUPRC'].max()-df['test_AUPRC'].iloc[0])*100:.1f}%)")
print("=" * 60)
