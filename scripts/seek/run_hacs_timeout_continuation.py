"""Package or verify allocation 16 offline. Execution has a separate explicit gate."""
import argparse
import json
import os
from pathlib import Path
import sys

import hacs_timeout_contract as contract
import hacs_timeout_io as transport
from hacs_timeout_roles import TimeoutRoles
from seek.storage import immutable_json, read_json

dual, require = contract.dual, contract.require


def resources(env):
    require(env.get("SLURM_JOB_ID", "").isdigit()
            and env.get("SLURM_JOB_NUM_NODES") == env.get("SLURM_NTASKS") == "1"
            and env.get("SLURM_CPUS_PER_TASK") == "8"
            and env.get("SLURM_MEM_PER_NODE") == str(96 * 1024)
            and env.get("SLURM_JOB_PARTITION") == "RTXA6Kq",
            "expected one RTXA6Kq task, eight CPUs and 96 GiB")
    # The pinned worker also measures both visible devices on every load.
    count = env.get("SLURM_GPUS_ON_NODE")
    ids = env.get("SLURM_STEP_GPUS") or env.get("SLURM_JOB_GPUS")
    require((count == "2" or (count is None and ids))
            and (not ids or (len(ids.split(",")) == len(set(ids.split(","))) == 2 and "" not in ids.split(","))),
            "expected two allocated GPUs")


def claim(plan, packet, review, authorization, stop):
    # One location across all job IDs and all implementation revisions.
    resources(os.environ)
    contract.authorize(plan, contract.sha(packet.read_bytes()), review, authorization)
    transport.remaining(stop)
    out = contract.OUTPUT
    out.mkdir(mode=0o700, exist_ok=False)
    immutable_json(out / "implementation.private.json", plan)
    immutable_json(out / "implementation-review.private.json", review)
    immutable_json(out / "execution-context.json", dict(
        implementation=authorization, slurm_job=os.environ["SLURM_JOB_ID"],
        controller_pid=os.getpid(), work_deadline=stop, packet=str(packet.resolve()),
        python=sys.version, job_start=os.environ["SLURM_JOB_START_TIME"],
        job_end=os.environ["SLURM_JOB_END_TIME"]))
    return out


def execute(args, stop):
    raw = args.packet.read_bytes()
    plan, files, decision = contract.verify(raw)
    review = read_json(args.implementation_review)
    contract.authorize(plan, contract.sha(raw), review, args.authorize_execution)
    study, parent, grounding = contract.live_check(plan, files)
    config = dual.base.settings(parent, plan)
    sys.path.insert(0, str(dual.ROOT))
    import seek_discovery
    seek_discovery.gpu()
    out = claim(plan, args.packet, review, args.authorize_execution, stop)
    immutable_json(out / "design-review.private.json", decision)
    backend = TimeoutRoles(config["agents"], out, plan, stop)

    def load(entry, generation):
        transport.remaining(stop)
        return seek_discovery.loader(entry, generation)

    result = dual.base.continue_run(config, plan, grounding, backend, load,
                                   dual.base.DevelopmentExposures(study, out), out,
                                   prepare_review=backend.prepare_review)
    print(json.dumps({k: result[k] for k in (
        "status", "failure", "hash", "anchors_stable", "cumulative_logical_defender_calls",
        "cumulative_physical_defender_attempts", "victim_discovery_charged", "anchors_charged",
        "scientific_confirmation")}, indent=2), flush=True)
    print("Private result", out / "result.json", flush=True)
    return 2 if result["failure"] else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    build = modes.add_parser("package")
    for arg in ("design-zip", "design-review", "output"):
        build.add_argument("--" + arg, required=True, type=Path)
    for name in ("verify", "check-live", "execute"):
        mode = modes.add_parser(name)
        mode.add_argument("--packet", type=Path, required=True)
    mode.add_argument("--implementation-review", type=Path, required=True)
    mode.add_argument("--authorize-execution", required=True, metavar="IMPLEMENTATION_HASH")
    args = parser.parse_args()
    if args.mode == "execute":
        resources(os.environ)
        stop = transport.work_deadline(os.environ)
        # Fork before model imports. The parent stays outside the workload group.
        code = transport.supervise(lambda: execute(args, stop), stop)
        if code == 124:
            print("Work stopped. Review the existing ledger before any further action.", file=sys.stderr)
        return code
    if args.mode == "package":
        report = contract.package(args.design_zip.read_bytes(), read_json(args.design_review), args.output)
    else:
        raw = args.packet.read_bytes()
        plan, files, _ = contract.verify(raw)
        if args.mode == "check-live":
            contract.live_check(plan, files)
        report = dict(status="verified", implementation_hash=plan["hash"], zip_sha256=contract.sha(raw),
                      live_cpu_replay=args.mode == "check-live", sources=len(plan["source_files"]),
                      model_calls=0, execution_authorized=False, job_submission_authorized=False)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())
