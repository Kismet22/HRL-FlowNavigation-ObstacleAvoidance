import argparse
import atexit
import csv
import os
import pickle

from benchmark_replay_utils import (
    HRL_COMPARE_CONFIG,
    build_env,
    build_high_level_agent,
    build_low_level_agent,
    replay_case,
    set_global_seeds,
    write_case_csvs,
)
from repo_paths import resolve_existing_path, resolve_model_path


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run fixed benchmark cases defined by flow_id + start/target pairs. "
            "Each row is treated as a fresh simulation reset, which is usually "
            "the right setup for PID-vs-HRL comparisons."
        )
    )
    parser.add_argument(
        "--pairs-file",
        type=str,
        required=True,
        help="CSV file containing fixed benchmark pairs.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./Experiment/pid_test/fixed_pair_runs",
        help="Directory where trajectories, sub-targets, and summaries will be saved.",
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default="",
        help=(
            "Optional subdirectory tag created under --output-dir. "
            "Use this to keep different data collection batches separate."
        ),
    )
    parser.add_argument(
        "--pid",
        type=str,
        choices=["5.5", "8.5"],
        default=None,
        help="Optional filter: only run rows whose Model_Token matches this PID version.",
    )
    parser.add_argument(
        "--hrl",
        action="store_true",
        help="Use the fixed HRL comparison models instead of the PID replay model for each row.",
    )
    parser.add_argument(
        "--eval-seed",
        type=int,
        default=0,
        help="Global evaluation seed used for high-level stochastic sampling.",
    )
    parser.add_argument(
        "--cylinder-diameter",
        type=float,
        default=16.0,
        help="Geometry setting used when running cases.",
    )
    parser.add_argument(
        "--flow-reference-diameter",
        type=float,
        default=16.0,
        help="Flow reference diameter used when running cases.",
    )
    parser.add_argument(
        "--agent-major-axis",
        type=float,
        default=8.0,
        help="Agent major axis used when running cases.",
    )
    parser.add_argument(
        "--u-inf",
        type=float,
        default=1.0,
        help="Inflow speed used when running cases.",
    )
    parser.add_argument(
        "--subgoal-radius",
        type=float,
        default=4.0,
        help="Subgoal radius used in PID replay mode. Ignored in --hrl mode.",
    )
    parser.add_argument(
        "--max-ll-steps",
        type=int,
        default=10,
        help="Maximum low-level steps per high-level subgoal in PID replay mode. Ignored in --hrl mode.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=300,
        help="Episode time limit used before the +20 rollout slack.",
    )
    return parser.parse_args()


def load_pairs(args):
    pairs_file = resolve_existing_path(args.pairs_file)
    with open(pairs_file, newline="") as f:
        rows = list(csv.DictReader(f))

    if args.pid is not None:
        rows = [row for row in rows if str(row.get("Model_Token", "")) == str(args.pid)]

    if not rows:
        raise ValueError(f"No usable rows found in {pairs_file}")

    return rows


def build_replay_row(pair_row, fallback_episode):
    return {
        "Episode": pair_row.get("Episode", fallback_episode),
        "Flow_ID": pair_row["Flow_ID"],
        "Start_X": pair_row["Start_X"],
        "Start_Y": pair_row["Start_Y"],
        "Target_X": pair_row["Target_X"],
        "Target_Y": pair_row["Target_Y"],
        "Re": pair_row.get("Re", "500"),
        "End_State": pair_row.get("End_State", ""),
        "End_time": pair_row.get("End_time", ""),
        "PID_Config_Tag": pair_row.get("PID_Config_Tag", ""),
        "PID_Target_Speed": pair_row.get("PID_Target_Speed", "6.0"),
    }


def ensure_model_paths():
    high_model_path = resolve_model_path(HRL_COMPARE_CONFIG["high_model_path"])
    low_model_path = resolve_model_path(HRL_COMPARE_CONFIG["low_model_path"])
    return high_model_path, low_model_path


def resolve_output_root(args):
    if not args.run_tag:
        return args.output_dir
    return os.path.join(args.output_dir, args.run_tag)


def main():
    args = parse_args()
    if args.hrl:
        args.subgoal_radius = HRL_COMPARE_CONFIG["subgoal_radius"]
        args.max_ll_steps = HRL_COMPARE_CONFIG["max_ll_steps"]

    pair_rows = load_pairs(args)
    output_root = resolve_output_root(args)
    os.makedirs(output_root, exist_ok=True)

    set_global_seeds(args.eval_seed)
    env, cleanup_env = build_env(args, replay_seed=args.eval_seed)
    try:
        hrl_high_model_path = None
        ppo_agent_hl_hrl = None
        ppo_agent_lc_hrl = None
        if args.hrl:
            hrl_high_model_path, hrl_low_model_path = ensure_model_paths()
            ppo_agent_hl_hrl = build_high_level_agent(env, hrl_high_model_path)
            ppo_agent_lc_hrl = build_low_level_agent(env, hrl_low_model_path)

        pid_high_agents = {}
        results = []

        for idx, pair_row in enumerate(pair_rows):
            pair_id = pair_row.get("Pair_ID", f"pair_{idx:04d}")
            model_token = str(pair_row.get("Model_Token", "")).strip()
            replay_row = build_replay_row(pair_row, fallback_episode=idx)

            if args.hrl:
                case_data = replay_case(
                    env,
                    ppo_agent_hl_hrl,
                    replay_row,
                    args,
                    model_token=model_token,
                    replay_mode="hrl",
                    ppo_agent_lc=ppo_agent_lc_hrl,
                )
                case_data["controller_label"] = "hrl"
                case_data["high_model_path"] = hrl_high_model_path
            else:
                if model_token not in pid_high_agents:
                    high_model_path = resolve_model_path(
                        os.path.join(".", "models", "extra_exp_pid", f"pid_{model_token}.pth")
                    )
                    pid_high_agents[model_token] = (
                        build_high_level_agent(env, high_model_path),
                        high_model_path,
                    )
                ppo_agent_hl_pid, high_model_path = pid_high_agents[model_token]
                case_data = replay_case(
                    env,
                    ppo_agent_hl_pid,
                    replay_row,
                    args,
                    model_token=model_token,
                    replay_mode="pid",
                )
                case_data["controller_label"] = f"pid_{model_token}"
                case_data["high_model_path"] = high_model_path

            case_data["pair_id"] = pair_id
            case_data["source_pairs_file"] = os.path.basename(args.pairs_file)
            case_data["model_token"] = model_token
            case_data["run_tag"] = args.run_tag

            case_dir = os.path.join(output_root, case_data["controller_label"])
            os.makedirs(case_dir, exist_ok=True)
            traj_csv_path, subtargets_csv_path = write_case_csvs(case_dir, case_data)
            case_data["trajectory_csv_path"] = traj_csv_path
            case_data["subtargets_csv_path"] = subtargets_csv_path
            results.append(case_data)
            print(
                f"saved {pair_id} | controller={case_data['controller_label']} | "
                f"flow={case_data['flow_id']} | end={case_data['actual_end_state']} | "
                f"time={case_data['actual_end_time']}"
            )

        summary_path = os.path.join(
            output_root,
            (
                f"summary_{'hrl' if args.hrl else 'pid'}"
                f"{'_pid' + args.pid.replace('.', 'p') if args.pid else ''}"
                f"_seed{args.eval_seed}.csv"
            ),
        )
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "pair_id",
                    "flow_id",
                    "start_x",
                    "start_y",
                    "target_x",
                    "target_y",
                    "controller_label",
                    "model_token",
                    "high_model_path",
                    "actual_end_state",
                    "actual_end_time",
                    "trajectory_csv_path",
                    "subtargets_csv_path",
                    "source_pairs_file",
                    "run_tag",
                ],
            )
            writer.writeheader()
            for item in results:
                writer.writerow(
                    {
                        "pair_id": item.get("pair_id", ""),
                        "flow_id": item.get("flow_id", ""),
                        "start_x": item.get("start_x", ""),
                        "start_y": item.get("start_y", ""),
                        "target_x": item.get("target_x", ""),
                        "target_y": item.get("target_y", ""),
                        "controller_label": item.get("controller_label", ""),
                        "model_token": item.get("model_token", ""),
                        "high_model_path": item.get("high_model_path", ""),
                        "actual_end_state": item.get("actual_end_state", ""),
                        "actual_end_time": item.get("actual_end_time", ""),
                        "trajectory_csv_path": item.get("trajectory_csv_path", ""),
                        "subtargets_csv_path": item.get("subtargets_csv_path", ""),
                        "source_pairs_file": item.get("source_pairs_file", ""),
                        "run_tag": item.get("run_tag", ""),
                    }
                )

        pickle_path = os.path.join(
            output_root,
            (
                f"results_{'hrl' if args.hrl else 'pid'}"
                f"{'_pid' + args.pid.replace('.', 'p') if args.pid else ''}"
                f"_seed{args.eval_seed}.pkl"
            ),
        )
        with open(pickle_path, "wb") as f:
            pickle.dump(results, f)

        print(f"Saved summary to {summary_path}")
        print(f"Saved raw results to {pickle_path}")
    finally:
        try:
            env.close()
        finally:
            try:
                atexit.unregister(cleanup_env)
            except Exception:
                pass


if __name__ == "__main__":
    main()
