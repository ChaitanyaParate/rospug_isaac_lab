#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 2 Automated Batch Queue Runner for RSS 2027
=================================================
Sequentially trains all experimental arms and random seeds in Isaac Lab:
  - Automatically detects and skips already-completed runs (e.g. arm1 seed 42)
  - Prioritizes treatment arm4 seed 42 immediately
  - Logs persistent queue status to logs/rsl_rl/rospug_phase2/QUEUE_STATUS.md
  - Gracefully handles interrupts (Ctrl+C) and cooldowns between runs

Usage:
  # Run full automated queue (skips completed arm1_seed_42 automatically):
  /home/chaitanya/isaacsim-env/bin/python scripts/run_phase2_queue.py

  # Dry-run to inspect execution schedule:
  /home/chaitanya/isaacsim-env/bin/python scripts/run_phase2_queue.py --dry_run

  # Target specific arms or seeds:
  /home/chaitanya/isaacsim-env/bin/python scripts/run_phase2_queue.py --arms arm4 arm3 --seeds 42 101
"""

import os
import sys
import time
import glob
import signal
import datetime
import argparse
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROSPUG_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
LOG_ROOT = os.path.join(ROSPUG_ROOT, "logs/rsl_rl/rospug_phase2")
STATUS_MD = os.path.join(LOG_ROOT, "QUEUE_STATUS.md")

# Arm configurations
ARM_CONFIGS = {
    "arm4": {
        "name": "arm4_fully_matched_treatment",
        "desc": "Fully Matched Treatment (50ms delay + calibrated 2nd-order observer)",
        "plant_delay_mode": "matched_50ms",
        "observer_type": "calibrated_2nd_order",
        "observer_receives_delayed_target": False,
    },
    "arm3": {
        "name": "arm3_matched_plant_nominal_obs",
        "desc": "Matched Plant Delay Only (50ms delay + nominal 40ms observer)",
        "plant_delay_mode": "matched_50ms",
        "observer_type": "nominal_1st_order",
        "observer_receives_delayed_target": False,
    },
    "arm5": {
        "name": "arm5_broad_delay_randomized",
        "desc": "Broad Delay Domain Randomization (20-80ms delay + nominal 40ms observer)",
        "plant_delay_mode": "broad_randomized",
        "observer_type": "nominal_1st_order",
        "observer_receives_delayed_target": False,
    },
    "arm1": {
        "name": "arm1_nominal_baseline",
        "desc": "Nominal Baseline Control (legacy 16.5-40ms delay + nominal 40ms observer)",
        "plant_delay_mode": "nominal_delay",
        "observer_type": "nominal_1st_order",
        "observer_receives_delayed_target": False,
    },
}

ALL_SEEDS = [42, 101, 2026, 31415]

# Interrupted flag
INTERRUPTED = False


def sigint_handler(signum, frame):
    global INTERRUPTED
    print("\n[QUEUE] Interrupt received (SIGINT). Completing current cleanup...")
    INTERRUPTED = True


signal.signal(signal.SIGINT, sigint_handler)


def update_env_cfg(arm_key: str):
    """Updates rospug_env_cfg.py with the arm parameters."""
    cfg = ARM_CONFIGS[arm_key]
    cfg_file = os.path.join(ROSPUG_ROOT, "source/rospug/rospug/tasks/direct/rospug/rospug_env_cfg.py")
    with open(cfg_file, "r") as f:
        lines = f.readlines()

    new_lines = []
    for line in lines:
        if line.strip().startswith("plant_delay_mode:"):
            new_lines.append(f'    plant_delay_mode: str = "{cfg["plant_delay_mode"]}"\n')
        elif line.strip().startswith("observer_type:"):
            new_lines.append(f'    observer_type: str = "{cfg["observer_type"]}"\n')
        elif line.strip().startswith("observer_receives_delayed_target:"):
            new_lines.append(f'    observer_receives_delayed_target: bool = {cfg["observer_receives_delayed_target"]}\n')
        else:
            new_lines.append(line)

    with open(cfg_file, "w") as f:
        f.writelines(new_lines)


def check_job_completed(arm_key: str, seed: int, max_iter: int = 3000):
    """Checks if a valid completed checkpoint exists for this arm and seed."""
    arm_name = ARM_CONFIGS[arm_key]["name"]
    pattern = os.path.join(LOG_ROOT, f"*{arm_name}_seed_{seed}*")
    matching_dirs = sorted(glob.glob(pattern))
    for d in matching_dirs:
        ckpt_a = os.path.join(d, f"model_{max_iter - 1}.pt")
        ckpt_b = os.path.join(d, f"model_{max_iter}.pt")
        if (os.path.exists(ckpt_a) and os.path.getsize(ckpt_a) > 0) or (os.path.exists(ckpt_b) and os.path.getsize(ckpt_b) > 0):
            rel_path = os.path.relpath(d, ROSPUG_ROOT)
            return True, rel_path
    return False, None


def generate_status_markdown(queue_status_list):
    """Generates a clean markdown table of queue progress."""
    os.makedirs(LOG_ROOT, exist_ok=True)
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    total = len(queue_status_list)
    done = sum(1 for item in queue_status_list if item["status"] == "COMPLETED")
    running = sum(1 for item in queue_status_list if item["status"] == "RUNNING")
    pending = sum(1 for item in queue_status_list if item["status"] == "PENDING")
    failed = sum(1 for item in queue_status_list if item["status"] == "FAILED")

    lines = [
        "# Phase 2 Batch Queue Status (RSS 2027)\n",
        f"**Last Updated:** `{now}`  ",
        f"**Progress:** `{done}/{total}` Completed | `{running}` Running | `{pending}` Pending | `{failed}` Failed\n",
        "| # | Arm | Arm Description | Seed | Status | Duration | Log Directory |",
        "|:---|:---|:---|:---|:---|:---|:---|",
    ]

    for idx, item in enumerate(queue_status_list, 1):
        status_badge = {
            "COMPLETED": "✅ **COMPLETED**",
            "RUNNING": "⏳ *RUNNING*",
            "PENDING": "⏸️ PENDING",
            "FAILED": "❌ **FAILED**",
            "SKIPPED": "⏭️ SKIPPED",
        }.get(item["status"], item["status"])

        dur_str = item.get("duration", "—")
        loc_str = f"`{item.get('log_dir', '—')}`" if item.get("log_dir") else "—"
        desc = ARM_CONFIGS[item["arm"]]["desc"]

        lines.append(f"| {idx} | `{item['arm']}` | {desc} | `{item['seed']}` | {status_badge} | {dur_str} | {loc_str} |")

    lines.append("\n---\n*Auto-generated by `scripts/run_phase2_queue.py`*.\n")

    with open(STATUS_MD, "w") as f:
        f.write("\n".join(lines))


def build_execution_queue(selected_arms, selected_seeds):
    """
    Constructs the execution schedule.
    Prioritizes seed 42 treatment first (arm4), then seed 42 controls (arm3, arm5),
    then remaining seeds across all arms.
    """
    queue = []
    # 1. Seed 42 runs first
    if 42 in selected_seeds:
        for arm in ["arm4", "arm3", "arm5", "arm1"]:
            if arm in selected_arms:
                queue.append((arm, 42))

    # 2. Subsequent seeds
    for seed in selected_seeds:
        if seed == 42:
            continue
        for arm in ["arm4", "arm1", "arm3", "arm5"]:
            if arm in selected_arms:
                queue.append((arm, seed))

    return queue


def main():
    parser = argparse.ArgumentParser(description="RSS 2027 Phase 2 Automated Batch Queue Runner")
    parser.add_argument("--arms", nargs="+", choices=list(ARM_CONFIGS.keys()), default=list(ARM_CONFIGS.keys()),
                        help="Arms to execute in queue (default: all)")
    parser.add_argument("--seeds", nargs="+", type=int, choices=ALL_SEEDS, default=ALL_SEEDS,
                        help="Seeds to execute in queue (default: 42 101 2026 31415)")
    parser.add_argument("--num_envs", type=int, default=4096, help="Number of parallel environments")
    parser.add_argument("--max_iterations", type=int, default=3000, help="Maximum training iterations per run")
    parser.add_argument("--cooldown", type=int, default=15, help="Cooldown seconds between consecutive runs")
    parser.add_argument("--force", action="store_true", help="Force re-run even if completed checkpoint exists")
    parser.add_argument("--dry_run", action="store_true", help="Print queue schedule without executing")
    args = parser.parse_args()

    planned_queue = build_execution_queue(args.arms, args.seeds)
    queue_items = []

    print("\n" + "=" * 80)
    print("   ROSPUG PHASE 2 AUTOMATED BATCH QUEUE RUNNER (RSS 2027)")
    print("=" * 80)
    print(f"Total planned runs: {len(planned_queue)}")
    print(f"Configured environments: {args.num_envs} | Max iterations: {args.max_iterations}")
    print(f"Logging directory: {LOG_ROOT}\n")

    # Initial scan of queue items
    for arm, seed in planned_queue:
        completed, loc = check_job_completed(arm, seed, args.max_iterations)
        status = "COMPLETED" if (completed and not args.force) else "PENDING"
        queue_items.append({
            "arm": arm,
            "seed": seed,
            "status": status,
            "duration": "Done (Pre-existing)" if completed else "—",
            "log_dir": loc if completed else None,
        })
        mark = "✓ [EXISTS]" if completed else "• [QUEUED]"
        print(f"  {mark} Arm: {arm:<5} | Seed: {seed:<6} | {ARM_CONFIGS[arm]['name']}")

    generate_status_markdown(queue_items)
    print(f"\nStatus markdown initialized: {STATUS_MD}\n")

    if args.dry_run:
        print("[DRY-RUN] Exiting without executing runs.")
        return

    # Execute pending queue
    python_bin = sys.executable
    train_script = os.path.join(ROSPUG_ROOT, "scripts/rsl_rl/train.py")

    for i, item in enumerate(queue_items):
        if INTERRUPTED:
            print("\n[QUEUE] Batch execution halted by user.")
            break

        arm = item["arm"]
        seed = item["seed"]
        arm_name = ARM_CONFIGS[arm]["name"]

        if item["status"] == "COMPLETED" and not args.force:
            print(f"[SKIP] {arm} (Seed {seed}) already completed at {item['log_dir']}. Skipping.")
            continue

        print("\n" + "#" * 80)
        print(f"  STARTING JOB {i + 1}/{len(queue_items)}: {arm_name} (Seed {seed})")
        print(f"  Arm Description: {ARM_CONFIGS[arm]['desc']}")
        print(f"  Start Time: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("#" * 80 + "\n")

        # 1. Update config
        update_env_cfg(arm)

        # 2. Update status tracking
        item["status"] = "RUNNING"
        item["start_time"] = time.time()
        generate_status_markdown(queue_items)

        # 3. Assemble command
        cmd = [
            python_bin, train_script,
            "--task=Template-Rospug-Direct-v0",
            f"--num_envs={args.num_envs}",
            f"--max_iterations={args.max_iterations}",
            f"--seed={seed}",
            "--experiment_name=rospug_phase2",
            f"--run_name={arm_name}_seed_{seed}",
        ]

        t0 = time.time()
        env = os.environ.copy()
        ret = subprocess.run(cmd, cwd=ROSPUG_ROOT, env=env)
        elapsed = time.time() - t0

        dur_str = str(datetime.timedelta(seconds=int(elapsed)))

        if ret.returncode == 0:
            item["status"] = "COMPLETED"
            item["duration"] = dur_str
            completed, loc = check_job_completed(arm, seed, args.max_iterations)
            item["log_dir"] = loc
            print(f"\n[JOB SUCCESS] Finished {arm_name} (Seed {seed}) in {dur_str}!")
        else:
            item["status"] = "FAILED"
            item["duration"] = f"Failed ({dur_str})"
            print(f"\n[JOB ERROR] Job {arm_name} (Seed {seed}) failed with returncode {ret.returncode}!")

        generate_status_markdown(queue_items)

        # Cooldown between runs
        if not INTERRUPTED and i + 1 < len(queue_items):
            print(f"\n[COOLDOWN] Waiting {args.cooldown} seconds before starting next run...")
            time.sleep(args.cooldown)

    print("\n" + "=" * 80)
    print("   PHASE 2 BATCH QUEUE EXECUTION COMPLETE")
    print("=" * 80)
    print(f"Final status table saved to: {STATUS_MD}\n")


if __name__ == "__main__":
    main()
