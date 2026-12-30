import argparse
import sys

from uranium import env


def main(argv: list[str] | None = None) -> int:
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)
    import signal

    if hasattr(signal, "SIGUSR1") and sys.stderr is not None:
        import faulthandler
        import io

        try:
            faulthandler.register(signal.SIGUSR1, all_threads=True)
        except io.UnsupportedOperation:
            pass
    env.load()
    from uranium.worker.supervise import adopt_parent_death

    adopt_parent_death()
    env.apply_malloc()
    env.apply_malloc_arenas()
    args = sys.argv[1:] if argv is None else argv
    from uranium.agent import cli as agent_cli
    from uranium.hostd import server as hostd_server
    from uranium.ladder import cli as ladder_cli

    if args[:1] == ["ladder"]:
        return ladder_cli.main(args[1:])
    if args[:1] == ["hostd"]:
        return hostd_server.main(args[1:])
    if args[:1] == ["run"]:
        from uranium.runner import run as runner

        return runner.main(args[1:])
    if args[:1] == ["eval-worker"]:
        from uranium.runner import evalworker

        return evalworker.worker_main(args[1:])
    if args[:1] == ["eval-status"]:
        from uranium.runner import evalworker

        return evalworker.status_main(args[1:])
    if args[:1] == ["train"]:
        from uranium import train

        return train.main(args[1:])
    if args[:1] == ["train2"]:
        from uranium import train2

        return train2.main(args[1:])
    if args[:1] == ["imagine-compare"]:
        from uranium import imagine_cmp

        return imagine_cmp.main(args[1:])
    if args[:1] == ["train-check"]:
        from uranium import train

        return train.check_main(args[1:])
    if args[:1] == ["train-compare"]:
        from uranium import train

        return train.compare_main(args[1:])
    if args[:1] == ["compare"]:
        from uranium.diag import compare

        return compare.main(args[1:])
    if args[:1] == ["compare2"]:
        from uranium.diag import compare2

        return compare2.main(args[1:])
    if args[:1] == ["calibrate"]:
        from uranium.runner import calibrate

        return calibrate.main(args[1:])
    if args[:1] == ["cmddump"]:
        import json
        from pathlib import Path

        from uranium.measure import eval_common

        bad = 0
        for rep in args[1:]:
            text = eval_common.cmddump(Path(rep))
            bad += text is None
            print(text if text is not None else json.dumps({"rep": rep, "error": "unreadable replay"}), flush=True)
        return 1 if bad or not args[1:] else 0
    if args[:1] == ["opsdump"]:
        from uranium.measure import opsdump

        return opsdump.main(args[1:])
    if args[:1] == ["dagger-round"]:
        from uranium.runner import dagger

        return dagger.main(args[1:])
    if args[:1] == ["keep-gate"]:
        from uranium.storage import keep

        return keep.main(args[1:])
    if args[:1] == ["branch"]:
        from uranium.runner import branch

        return branch.main(args[1:])
    if args[:1] == ["plan-check"]:
        from uranium.runner import seeds

        return seeds.main(args[1:])
    p = argparse.ArgumentParser(prog="python -m uranium", description="Uranium")
    sub = p.add_subparsers(dest="cmd", required=True)
    ladder_cli.add_parser(sub)
    hostd_server.add_parser(sub)
    agent_cli.add_parser(sub)
    from uranium.worker import cli as worker_cli

    worker_cli.add_parsers(sub)
    sub.add_parser("plan-check", help="plan seed range check (050-R19)", add_help=False)
    sub.add_parser("run", help="run a matchup plan on hostd hosts (020)", add_help=False)
    sub.add_parser("dagger-round", help="DAgger round games: plan, play parts, merge, memory monitor (041-R22)", add_help=False)
    sub.add_parser("keep-gate", help="copy a run checkpoint to gate/ on the shared drive, never pruned (061-R6)", add_help=False)
    sub.add_parser("branch", help="losing-situation branch games: trunk and branch plans of an evaluation job, points, collect (051-R17)", add_help=False)
    sub.add_parser("cmddump", help="replay command stream as JSON (050-R9)", add_help=False)
    sub.add_parser("opsdump", help="052 ops metrics from 048 shards", add_help=False)
    sub.add_parser("eval-worker", help="play an evaluation job's games while holding its lease (020-R15)", add_help=False)
    sub.add_parser("eval-status", help="evaluation job progress, merged records and summaries per stage (020-R15)", add_help=False)
    sub.add_parser("calibrate", help="measure concurrent games for hostd (020-R10)", add_help=False)
    sub.add_parser("train", help="stage 1 world model + belief training (035, 036, 041-R2)", add_help=False)
    sub.add_parser("train2", help="stage 2 BC fine-tuning: BC, imagine head, critic, world model + belief (041)", add_help=False)
    sub.add_parser("imagine-compare", help="imagine head size comparison on a frozen stage 1 trunk: train, eval, report (041-R35)", add_help=False)
    sub.add_parser("train-check", help="first short run checks: gradient size per term, seed spread, update size / lr (K254, D13, D14)", add_help=False)
    sub.add_parser("train-compare", help="compare 30-update loss curves of two training runs (032-R19)", add_help=False)
    a = p.parse_args(args)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
