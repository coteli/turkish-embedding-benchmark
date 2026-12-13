#!/usr/bin/env python3
"""
4 Türkçe Embedding Benchmark Modelini Hugging Face'ten İndirme ve
watsonx.ai Air-Gapped Ortam İçin Tam Bağımsız (Self-Contained) ZIP Paketleme Betiği.

Kullanım örnekleri:
  # Tüm 4 modeli ./models altına indir:
  python download_and_package_models.py

  # Yalnızca belirli modelleri indir:
  python download_and_package_models.py --models e5-large nomic-v2

  # İndirdikten sonra watsonx.ai Project > Assets yüklemesine hazır ZIP üret:
  python download_and_package_models.py --zip

  # Gated modeller (embeddinggemma-2, bilge-embedding-1b) için token ile:
  HF_TOKEN=hf_xxx python download_and_package_models.py --zip
"""

import os

# Kurumsal / yerel ağlarda hf-xet CAS hatalarını önlemek için standart HTTPS indirme
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError

MODELS = {
    "e5-large": {
        "repo_id": "intfloat/multilingual-e5-large",
        "dir_name": "multilingual-e5-large",
        "zip_name": "multilingual-e5-large.zip",
        "gated": False,
        "notes": "560M param, 1024 dim, 512 max tokens",
    },
    "embeddinggemma-2": {
        "repo_id": "google/embeddinggemma-2",
        "dir_name": "embeddinggemma-2",
        "zip_name": "embeddinggemma-2.zip",
        "gated": True,
        "notes": "270M text backbone (text-only yüklenir), 768 dim, 8192 max tokens",
    },
    "nomic-v2": {
        "repo_id": "nomic-ai/nomic-embed-text-v2-moe",
        "dir_name": "nomic-embed-text-v2-moe",
        "zip_name": "nomic-embed-text-v2-moe.zip",
        "gated": False,
        "notes": "475M total / 305M active MoE, 768 dim, 512 max tokens",
    },
    "bilge-1b": {
        "repo_id": "BILGEM-AI/Bilge-embedding-1B",
        "dir_name": "bilge-embedding-1b",
        "zip_name": "bilge-embedding-1b.zip",
        "gated": True,
        "notes": "1B Türkçe odaklı decoder tabanlı model, 2048 dim, 8192 max tokens",
    },
}


def folder_size_mb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024 ** 2)


def vendor_external_auto_map(model_dir: Path, token: str | None) -> None:
    """
    Air-gapped watsonx.ai uyumluluğu:
    Bazı modeller (ör. nomic-embed-text-v2-moe) config.json içindeki auto_map alanında
    harici bir HF reposuna ('nomic-ai/nomic-bert-2048--modeling_hf_nomic_bert.NomicBertModel')
    referans verir. İnternete kapalı ortamda bu harici dosyaları çekmeye çalışıp hata vermemesi
    için ilgili .py dosyalarını model klasörüne indirir ve auto_map'i yerel referansa çevirir.
    """
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    auto_map = cfg.get("auto_map")
    if not isinstance(auto_map, dict):
        return

    updated = False
    new_auto_map = {}
    downloaded_modules = set()

    for key, val in auto_map.items():
        if isinstance(val, str) and "--" in val:
            ext_repo, mod_cls = val.split("--", 1)
            mod_name = mod_cls.split(".", 1)[0]
            py_filename = f"{mod_name}.py"
            if (ext_repo, py_filename) not in downloaded_modules:
                print(f"  -> Air-gapped bağımlılık indiriliyor: {ext_repo}/{py_filename}")
                cached = hf_hub_download(repo_id=ext_repo, filename=py_filename, token=token)
                shutil.copy2(cached, model_dir / py_filename)
                downloaded_modules.add((ext_repo, py_filename))
            new_auto_map[key] = mod_cls
            updated = True
        else:
            new_auto_map[key] = val

    if updated:
        cfg["auto_map"] = new_auto_map
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print("  -> config.json auto_map yerel dosyalara yönlendirildi (air-gapped hazır).")


def zip_directory(source_dir: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  -> ZIP oluşturuluyor: {zip_path}")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for file_path in sorted(source_dir.rglob("*")):
            if file_path.is_file():
                arcname = Path(source_dir.name) / file_path.relative_to(source_dir)
                zf.write(file_path, arcname)
    size_mb = zip_path.stat().st_size / (1024 ** 2)
    print(f"  -> ZIP hazır ({size_mb:.1f} MB, hızlı açılım için ZIP_STORED)")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Embedding benchmark modellerini indirir ve isteğe bağlı olarak watsonx.ai için ZIP paketler."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS.keys()),
        default=list(MODELS.keys()),
        help="İndirilecek model anahtarları (varsayılan: tümü).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Modellerin indirileceği kök klasör (varsayılan: ./models).",
    )
    parser.add_argument(
        "--zip",
        action="store_true",
        help="İndirilen her model için ./model_zips altında watsonx.ai uyumlu ZIP oluştur.",
    )
    parser.add_argument(
        "--zips-dir",
        type=Path,
        default=Path("model_zips"),
        help="ZIP dosyalarının yazılacağı klasör (varsayılan: ./model_zips).",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"),
        help="Hugging Face erişim token'ı (veya HF_TOKEN ortam değişkeni).",
    )
    args = parser.parse_args()

    args.models_dir.mkdir(parents=True, exist_ok=True)
    failures = []

    print("=" * 78)
    print("Türkçe Embedding Benchmark — Model İndirme ve Paketleme Aracı")
    print("=" * 78)

    for key in args.models:
        spec = MODELS[key]
        target_dir = args.models_dir / spec["dir_name"]
        print(f"\n[{key}] {spec['repo_id']} ({spec['notes']})")
        if spec["gated"] and not args.token:
            print(
                "  [UYARI] Bu model Hugging Face'te lisans onayı (gated) gerektirir. "
                "HF_TOKEN verilmemişse ve yerel hf login yoksa indirme başarısız olabilir."
            )

        try:
            snapshot_download(
                repo_id=spec["repo_id"],
                local_dir=str(target_dir),
                token=args.token,
                ignore_patterns=["*.msgpack", "*.h5", "flax_model*", "tf_model*", "onnx/*"],
            )
            vendor_external_auto_map(target_dir, args.token)
            print(f"  -> İndirildi: {target_dir} ({folder_size_mb(target_dir):.1f} MB)")

            if args.zip:
                zip_directory(target_dir, args.zips_dir / spec["zip_name"])

        except (GatedRepoError, HfHubHTTPError) as exc:
            print(f"  [HATA] İndirilemedi ({spec['repo_id']}): {exc}")
            if spec["gated"]:
                print(
                    f"  -> Çözüm: https://huggingface.co/{spec['repo_id']} sayfasında lisansı onaylayın "
                    "ve `HF_TOKEN=hf_... python download_and_package_models.py` ile tekrar çalıştırın."
                )
            failures.append(key)
        except Exception as exc:
            print(f"  [HATA] Beklenmeyen hata ({spec['repo_id']}): {exc}")
            failures.append(key)

    print("\n" + "=" * 78)
    if args.zip:
        print("watsonx.ai Project > Assets bölümüne yüklenecek önerilen dosyalar:")
        for key in args.models:
            print(f"  - {MODELS[key]['zip_name']}")
        print("  - fiue.pdf")
        print("  - fiue_qa_dataset.json")
    if failures:
        print(f"Tamamlanamayan modeller: {', '.join(failures)}")
        return 1
    print("Tüm seçili modeller başarıyla hazırlandı.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
