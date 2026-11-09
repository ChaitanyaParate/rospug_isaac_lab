#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
setup_industrial_assets.py -- Extract & Index NVIDIA OpenUSD Industrial Assets Pack
===================================================================================
Extracts /home/chaitanya/Downloads/Industrial_NVD@10012.zip (1.8 GB) into
/home/chaitanya/rospug/assets/industrial_pack/ and generates an asset manifest
(industrial_manifest.json) categorizing solid 2D-LiDAR-compatible obstacles:
  - cardboard_boxes (Cardbox_A1..D3)
  - wooden_crates   (WoodenCrate_A1..D1)
  - pallets         (Pallet_A1..C1, Pallets_A1..A5)
  - safety_fencing  (MetalFencing_A1..A3, CornerRail_A1)
  - racks_shelves   (RackSmall_A1..A9, RackLargeEmpty_A1..A2, etc.)
  - warehouse_piles (WarehousePile_A1..A7)

Usage:
  /home/chaitanya/isaacsim-env/bin/python scripts/setup_industrial_assets.py
"""

import argparse
import glob
import json
import os
import sys
import zipfile

ROSPUG_ROOT = "/home/chaitanya/rospug"
DEFAULT_ZIP_PATH = "/home/chaitanya/Downloads/Industrial_NVD@10012.zip"
TARGET_ASSET_DIR = os.path.join(ROSPUG_ROOT, "assets", "industrial_pack")
MANIFEST_PATH = os.path.join(TARGET_ASSET_DIR, "industrial_manifest.json")


def find_zip_archive(explicit_path: str | None = None) -> str:
    if explicit_path and os.path.isfile(explicit_path):
        return explicit_path
    if os.path.isfile(DEFAULT_ZIP_PATH):
        return DEFAULT_ZIP_PATH
    candidates = glob.glob(os.path.expanduser("~/Downloads/*Industrial*.zip"))
    if candidates:
        return sorted(candidates)[0]
    raise FileNotFoundError(
        f"Could not find Industrial Assets Pack zip at {DEFAULT_ZIP_PATH} or ~/Downloads/*Industrial*.zip"
    )


def extract_archive(zip_path: str, extract_to: str, force: bool = False) -> None:
    os.makedirs(extract_to, exist_ok=True)
    marker = os.path.join(extract_to, ".extracted_complete")
    if os.path.isfile(marker) and not force:
        print(f"[INFO] Archive already extracted at: {extract_to}")
        return

    print(f"[INFO] Extracting {zip_path} -> {extract_to} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        total = len(members)
        for idx, member in enumerate(members, 1):
            zf.extract(member, extract_to)
            if idx % 200 == 0 or idx == total:
                print(f"  Extracted {idx}/{total} files ({100.0 * idx / total:.1f}%)")

    with open(marker, "w", encoding="utf-8") as f:
        f.write(f"Extracted from {zip_path}\n")
    print("[SUCCESS] Extraction complete.")


def build_asset_manifest(asset_root: str) -> dict:
    usd_files = sorted(
        glob.glob(os.path.join(asset_root, "**", "*.usd"), recursive=True)
    )
    categories = {
        "cardboard_boxes": [],
        "wooden_crates": [],
        "pallets": [],
        "safety_fencing": [],
        "racks_shelves": [],
        "warehouse_piles": [],
        "buildings_stages": [],
    }

    for path in usd_files:
        rel = os.path.relpath(path, asset_root)
        fname = os.path.basename(path)
        if "/.thumbs/" in rel:
            continue
        if "Cardbox" in fname or "/Cardboard/" in rel:
            categories["cardboard_boxes"].append(path)
        elif "WoodenCrate" in fname or "/Wooden/" in rel:
            categories["wooden_crates"].append(path)
        elif "Pallet" in fname or "/Pallets/" in rel:
            categories["pallets"].append(path)
        elif "Fencing" in fname or "Rail" in fname or "Ramp" in fname or "/Railing/" in rel:
            categories["safety_fencing"].append(path)
        elif "Rack" in fname or "/Racks/" in rel or "/Shelves/" in rel:
            categories["racks_shelves"].append(path)
        elif "Pile" in fname or "/Piles/" in rel:
            categories["warehouse_piles"].append(path)
        elif "Warehouse" in fname or "MarkingLines" in fname or "/Buildings/" in rel or "/Stages/" in rel:
            categories["buildings_stages"].append(path)

    # Curated primary obstacle set for ROSpug 2D LiDAR (solid vertical profile at z = 0.19m)
    lidar_solid_obstacles = (
        categories["cardboard_boxes"]
        + categories["wooden_crates"]
        + [p for p in categories["safety_fencing"] if "Fencing" in os.path.basename(p)]
        + [p for p in categories["pallets"] if "Pallets_A" in os.path.basename(p)]
    )

    manifest = {
        "asset_root": asset_root,
        "total_usd_files": len(usd_files),
        "lidar_scan_height_m": 0.191,
        "categories": categories,
        "lidar_solid_obstacles": lidar_solid_obstacles,
    }

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "=" * 72)
    print("  NVIDIA OpenUSD Industrial Assets Pack Manifest Summary")
    print("=" * 72)
    for cat, items in categories.items():
        print(f"  - {cat:20s}: {len(items):3d} USD assets")
    print(f"  - {'lidar_solid_obstacles':20s}: {len(lidar_solid_obstacles):3d} curated obstacles (z=0.19m solid)")
    print(f"  Manifest saved to: {MANIFEST_PATH}")
    print("=" * 72 + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Setup NVIDIA Industrial OpenUSD Assets Pack for ROSpug Stage 2B")
    parser.add_argument("--zip", type=str, default=None, help="Path to Industrial_NVD@10012.zip")
    parser.add_argument("--force", action="store_true", help="Force re-extraction")
    args = parser.parse_args()

    zip_path = find_zip_archive(args.zip)
    extract_archive(zip_path, TARGET_ASSET_DIR, force=args.force)
    build_asset_manifest(TARGET_ASSET_DIR)


if __name__ == "__main__":
    main()

