import argparse

from test import success_rate_test


def main():
    parser = argparse.ArgumentParser(description="Run success_rate_test directly.")
    parser.add_argument("--id", type=int, default=0, help="Random seed (0=random, otherwise fixed)")
    parser.add_argument(
        "--control",
        type=str,
        choices=["HRL", "HEADING", "JOINT"],
        default="HRL",
        help="Control mode for success_rate_test",
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=["avoid", "free"],
        default="avoid",
        help="Task mode for success_rate_test",
    )
    parser.add_argument(
        "--u-inf",
        type=float,
        default=1.0,
        help="Initial inflow speed for success_rate_test",
    )
    args = parser.parse_args()

    success_rate_test(
        control_mode=args.control,
        _id_in=args.id,
        TASK_MODE=args.task,
        _u_inf=args.u_inf,
    )


if __name__ == "__main__":
    main()
