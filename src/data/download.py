"""数据集下载工具模块。

负责从外部数据库拉取本项目所需的原始数据，包括：
  1. ChEMBL：α-Synuclein 聚集抑制活性数据（基于靶点 CHEMBL6152）。
  2. B3DB：血脑屏障 (BBB) 穿透性二分类数据集。
  3. AlphaFold DB：α-Synuclein 蛋白结构 (PDB) 及置信度文件。

所有下载均带重试与本地缓存校验逻辑，避免网络抖动或服务端错误导致脏数据。
"""
import urllib.request
import pandas as pd
from pathlib import Path
from typing import Optional
import time
import sys

# 将项目根加入 sys.path，使直接运行本脚本时也能导入 src.utils.paths
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils.paths import resolve


def download_asyn_data(
    output_path: str = str(resolve("data", "raw", "chembl", "asyn_raw.csv")),
    target_chembl_id: str = "CHEMBL6152",
    max_retries: int = 3
) -> pd.DataFrame:
    """从 ChEMBL 拉取指定靶点的活性数据并落盘为 CSV。

    Args:
        output_path: 输出 CSV 路径，父目录会自动创建。
        target_chembl_id: ChEMBL 靶点 ID，默认为 α-Synuclein (CHEMBL6152)。
        max_retries: 最大重试次数。ChEMBL 接口偶发超时/限流，重试可提升成功率。

    Returns:
        含活性数据的 DataFrame；查询无结果时返回空 DataFrame。
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading α-Syn aggregation data from ChEMBL...")
    print(f"Target: {target_chembl_id} (α-Synuclein human)")

    # 直接调用 ChEMBL REST API（绕开 chembl_webresource_client → requests_cache → sqlite 链）。
    # 在 Windows + AppLocker 环境下 requests_cache 无法创建 SQLite 缓存文件，导致整条依赖链
    # 报 sqlite3.OperationalError。urllib 是标准库，无外部依赖、无缓存写入，最稳。
    import json
    from urllib.parse import urlencode

    base_url = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
    # 仅保留常见活性测度，便于后续统一转换为 pChEMBL；pchembl_value 已对测度做归一化，
    # 是后续二分类阈值的基础，必须非空。
    # 注意：ChEMBL REST API 对 __in 操作符要求重复传递同名参数，不能用逗号分隔。
    fixed_params = [
        ("target_chembl_id", target_chembl_id),
        ("standard_type__in", "IC50"),
        ("standard_type__in", "Ki"),
        ("standard_type__in", "Kd"),
        ("standard_type__in", "Inhibition"),
        ("pchembl_value__isnull", "false"),
    ]
    # 与原 .only([...]) 对齐：只取后续预处理需要的字段，减小传输与落盘体积
    keep_fields = [
        "molecule_chembl_id", "canonical_smiles", "standard_value",
        "standard_units", "standard_type", "pchembl_value",
        "assay_chembl_id", "assay_description",
    ]
    # 单页 50 条：ChEMBL 服务端偶发提前关闭连接（IncompleteRead），
    # 较小的页体积可显著降低截断概率，且配合分页重试更易恢复。
    page_limit = 50
    # 单页最大重试次数：服务端 IncompleteRead 是间歇性的，重试本页比丢弃整批数据更划算
    page_max_retries = 5

    # 重试循环：网络接口不稳定，多次尝试比单次失败更鲁棒
    for attempt in range(max_retries):
        try:
            all_records: list = []
            offset = 0
            total_count = None
            print(f"Querying ChEMBL (attempt {attempt + 1}/{max_retries})...")
            # 分页拉取，直到累计记录数达到 total_count 或本页返回空
            while True:
                params = fixed_params + [
                    ("limit", page_limit),
                    ("offset", offset),
                ]
                url = f"{base_url}?{urlencode(params)}"
                # 单页重试：IncompleteRead 是间歇性的，重读本页通常即可恢复
                payload = None
                for page_try in range(page_max_retries):
                    try:
                        req = urllib.request.Request(
                            url,
                            headers={
                                "Accept": "application/json",
                                # 不请求 gzip：压缩流的截断不可恢复，明文截断有时仍可补救
                                "User-Agent": "Mozilla/5.0",
                            },
                        )
                        with urllib.request.urlopen(req, timeout=60) as resp:
                            raw = resp.read()
                        payload = json.loads(raw)
                        break
                    except Exception as page_err:
                        # IncompleteRead / 超时 / JSON 解析失败均重试本页
                        if page_try < page_max_retries - 1:
                            wait = (page_try + 1) * 2
                            print(f"  Page fetch failed (try {page_try + 1}/{page_max_retries}): {page_err}; retry in {wait}s")
                            time.sleep(wait)
                        else:
                            raise
                if payload is None:
                    raise RuntimeError(f"Failed to fetch page at offset {offset} after {page_max_retries} tries")
                page = payload.get("activities", []) or []
                if not page:
                    break
                # 只保留需要的字段，丢弃其余以节省内存
                for rec in page:
                    all_records.append({k: rec.get(k) for k in keep_fields})
                if total_count is None:
                    total_count = payload.get("page_meta", {}).get("total_count")
                    print(f"  Total records reported by ChEMBL: {total_count}")
                offset += len(page)
                print(f"  Fetched {len(all_records)}/{total_count}")
                # 本页不足一页 ⇒ 已到末尾；或累计已达 total_count ⇒ 终止
                if len(page) < page_limit:
                    break
                if total_count is not None and len(all_records) >= total_count:
                    break
                # 礼貌性间隔，避免触发 ChEMBL 限流
                time.sleep(0.5)
            if not all_records:
                print("Warning: No data returned from ChEMBL query")
                return pd.DataFrame()
            df = pd.DataFrame(all_records)
            df.to_csv(output_path, index=False)
            print(f"Downloaded {len(df)} records → {output_path}")
            return df
        except Exception as e:
            print(f"Error on attempt {attempt + 1}: {e}")
            if attempt < max_retries - 1:
                # 退避等待时间随尝试次数线性增长，缓解短时间内的限流压力
                wait_time = (attempt + 1) * 5
                print(f"Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
            else:
                # 重试耗尽后给出人工下载入口，便于离线补救
                print("Max retries reached. Please download manually from:")
                print(f"https://www.ebi.ac.uk/chembl/target_report_card/{target_chembl_id}/")
                raise


def download_bbb_data(
    output_path: str = str(resolve("data", "raw", "bbb", "bbb_raw.tsv")),
    source: str = "b3db"
) -> pd.DataFrame:
    """下载 BBB 穿透性数据集。

    Args:
        output_path: 输出 TSV 路径。
        source: 数据源名称，目前仅支持 "b3db"。

    Returns:
        含 BBB 标签的化合物 DataFrame。

    Raises:
        ValueError: 当 source 不被支持时。
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading BBB penetration dataset from {source.upper()}...")
    if source == "b3db":
        url = "https://raw.githubusercontent.com/theochem/B3DB/main/B3DB/B3DB_classification.tsv"
        try:
            print(f"Downloading from: {url}")
            urllib.request.urlretrieve(url, output_path)
            print(f"Downloaded → {output_path}")
            df = pd.read_csv(output_path, sep="\t")
            print(f"Loaded {len(df)} compounds")
            print(f"Columns: {list(df.columns)}")
            return df
        except Exception as e:
            print(f"Error downloading B3DB: {e}")
            print("Please download manually from:")
            print("https://github.com/theochem/B3DB")
            raise
    else:
        raise ValueError(f"Unknown BBB data source: {source}")
def _is_valid_alphafold_file(path: Path) -> bool:
    """校验已下载的 AlphaFold 文件是否为有效内容（而非 XML 错误页）。

    AlphaFold 服务端在出错（如版本下线、ID 不存在）时不会返回 4xx/5xx，
    而是返回 HTTP 200 + XML 格式的错误文档。因此仅靠 urllib 无法区分成功/失败，
    必须读取文件头部判断是否为 `<?xml` 起始的 XML 错误页，从而避免把错误页
    当作真实结构文件缓存下来，导致后续解析失败。

    Args:
        path: 待校验的本地文件路径。


    Returns:
        True 表示文件存在且非 XML 错误页；False 表示文件不存在、读取失败或是错误页。
    """
    if not path.exists():
        return False
    try:
        with open(path, 'r', encoding='utf-8') as f:
            # 仅读前 200 字节即可判定 XML 头，避免对大文件做全量读取
            header = f.read(200)
        return not header.startswith("<?xml")
    except Exception:
        # 二进制文件或权限问题等异常一律视为无效，触发重新下载
        return False


def _get_alphafold_urls(uniprot_id: str = "P37840") -> dict:
    """调用 AlphaFold 数据库应用程序接口，获取最新下载链接。

    Args:
        uniprot_id: UniProt 蛋白 ID，默认 P37840（人源 α-Synuclein）。

    Returns:
        含 pdb/pae/confidence/cif 四类文件下载链接的字典。API 失败时回退到
        固定的 v6 URL，保证下载流程不至于因接口异常而完全中断。
    """
    import json
    api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}"
    try:
        req = urllib.request.Request(
            api_url,
            # 加 User-Agent 避免被反爬拦截；指定 Accept 头确保返回 JSON
            headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            predictions = json.loads(resp.read())
        for pred in predictions:
            # 只取 UniProt 主条目（F1 = 第一个片段），过滤 isoform 等子条目
            if pred.get("isUniProt", False) and pred["entryId"] == f"AF-{uniprot_id}-F1":
                version = pred.get("latestVersion", 6)
                print(f"  Found canonical entry {pred['entryId']} v{version}")
                return {
                    "pdb": pred["pdbUrl"],
                    "pae": pred["paeDocUrl"],
                    "confidence": pred["plddtDocUrl"],
                    "cif": pred.get("cifUrl", ""),
                }
    except Exception as e:
        print(f"  Warning: AlphaFold API query failed: {e}")
    # API 不可用时回退到硬编码 v6 URL（2025-08 已知的稳定版本），保证可用性
    base_url = "https://alphafold.ebi.ac.uk/files"
    print(f"  Using fallback URLs (v6)")
    return {
        "pdb": f"{base_url}/AF-{uniprot_id}-F1-model_v6.pdb",
        "pae": f"{base_url}/AF-{uniprot_id}-F1-predicted_aligned_error_v6.json",
        "confidence": f"{base_url}/AF-{uniprot_id}-F1-confidence_v6.json",
    }


def download_alphafold_structure(
    output_dir: str = str(resolve("data", "raw", "alphafold")),
    uniprot_id: str = "P37840"
) -> dict:
    """下载 α-Synuclein 的 AlphaFold2 预测结构及辅助文件。

    Args:
        output_dir: 输出目录，不存在会自动创建。
        uniprot_id: UniProt ID，默认 P37840（α-Synuclein）。

    Returns:
        成功下载的文件路径字典，key 为 pdb/pae/confidence 等类型，
        value 为本地路径字符串；某类文件下载失败则不会出现在结果中。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading AlphaFold2 structure for {uniprot_id} (α-Synuclein)...")

    urls = _get_alphafold_urls(uniprot_id)
    files = {
        "pdb": output_dir / "alpha_syn_af2.pdb",
        "pae": output_dir / "alpha_syn_pae.json",
        "confidence": output_dir / "alpha_syn_confidence.json",
    }
    downloaded_files = {}

    for key, url in urls.items():
        # 跳过空 URL（如 cif 可能为空）或不在 files 字典中的类型
        if not url or key not in files:
            continue
        path = files[key]
        # 缓存命中且内容有效时跳过下载，节省带宽与时间
        if _is_valid_alphafold_file(path):
            print(f"  ✓ Already downloaded (valid): {path.name}")
            downloaded_files[key] = str(path)
            continue
        try:
            print(f"  Downloading {key}...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            with open(path, 'wb') as f:
                f.write(data)
            # 下载后立即校验：若为 XML 错误页则删除，避免污染缓存
            if _is_valid_alphafold_file(path):
                print(f"  ✓ Downloaded → {path.name} ({len(data):,} bytes)")
                downloaded_files[key] = str(path)
            else:
                print(f"  ✗ Downloaded file is invalid (XML error), removing: {path.name}")
                path.unlink()
        except Exception as e:
            print(f"  ✗ Error downloading {key}: {e}")

    if not downloaded_files:
        print("No files downloaded. Please check manually:")
        print(f"  https://alphafold.ebi.ac.uk/entry/{uniprot_id}")
    return downloaded_files


def download_all_datasets():
    """一键下载本项目所需的全部数据集（ChEMBL / B3DB / AlphaFold）。

    三个数据源相互独立，单个失败不会中断其余下载，便于在网络环境不均衡时
    部分恢复。
    """
    print("=" * 60)
    print("Downloading all datasets for α-Syn screening project")
    print("=" * 60)
    print("\n[1/3] ChEMBL α-Synuclein data")
    try:
        asyn_df = download_asyn_data()
        print(f"✓ ChEMBL data: {len(asyn_df)} records")
    except Exception as e:
        print(f"✗ ChEMBL download failed: {e}")
    print("\n[2/3] BBB penetration dataset")
    try:
        bbb_df = download_bbb_data()
        print(f"✓ BBB data: {len(bbb_df)} compounds")
    except Exception as e:
        print(f"✗ BBB download failed: {e}")
    print("\n[3/3] AlphaFold2 α-Synuclein structure")
    try:
        af_files = download_alphafold_structure()
        print(f"✓ AlphaFold files: {list(af_files.keys())}")
    except Exception as e:
        print(f"✗ AlphaFold download failed: {e}")
    print("\n" + "=" * 60)
    print("Download complete!")
    print("=" * 60)


if __name__ == "__main__":
    download_all_datasets()
