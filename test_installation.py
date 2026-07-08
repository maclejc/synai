"""
用于验证所有组件安装情况的测试脚本。
"""

def test_imports():
    """导入所有必填包。"""
    print("=" * 60)
    print("Testing Package Imports")
    print("=" * 60)

    try:
        import pandas as pd
        print(f"✓ pandas {pd.__version__}")
    except Exception as e:
        print(f"✗ pandas: {e}")

    try:
        import numpy as np
        print(f"✓ numpy {np.__version__}")
    except Exception as e:
        print(f"✗ numpy: {e}")

    try:
        from rdkit import Chem
        print(f"✓ RDKit {Chem.rdBase.rdkitVersion}")
    except Exception as e:
        print(f"✗ RDKit: {e}")

    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  CUDA version: {torch.version.cuda}")
            print(f"  GPU count: {torch.cuda.device_count()}")
            print(f"  GPU name: {torch.cuda.get_device_name(0)}")
    except Exception as e:
        print(f"✗ PyTorch: {e}")

    try:
        import torch_geometric
        print(f"✓ PyTorch Geometric {torch_geometric.__version__}")
    except Exception as e:
        print(f"✗ PyTorch Geometric: {e}")


def test_data():
    """Test if data files exist."""
    from pathlib import Path

    print("\n" + "=" * 60)
    print("Testing Data Files")
    print("=" * 60)

    files = [
        "data/processed/asyn_agg_train.csv",
        "data/processed/asyn_agg_val.csv",
        "data/processed/asyn_agg_test.csv",
        "data/processed/bbb_train.csv",
        "data/processed/bbb_test.csv",
    ]

    for file in files:
        path = Path(file)
        if path.exists():
            print(f"✓ {file} ({path.stat().st_size // 1024} KB)")
        else:
            print(f"✗ {file} (not found)")


def test_molecular_graph():
    """Test molecular graph construction."""
    print("\n" + "=" * 60)
    print("Testing Molecular Graph Construction")
    print("=" * 60)

    try:
        from src.data.graph_builder import mol_to_graph

        # Test simple molecule
        smiles = "CCO"  # Ethanol
        graph = mol_to_graph(smiles, label=1.0)

        if graph is not None:
            print(f"✓ Graph construction successful")
            print(f"  Nodes: {graph.x.shape[0]}")
            print(f"  Node features: {graph.x.shape[1]} dim")
            print(f"  Edges: {graph.edge_index.shape[1]}")
            print(f"  Edge features: {graph.edge_attr.shape[1]} dim")
        else:
            print("✗ Graph construction failed")

    except Exception as e:
        print(f"✗ Graph construction error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_imports()
    test_data()
    test_molecular_graph()

    print("\n" + "=" * 60)
    print("Installation Test Complete!")
    print("=" * 60)
