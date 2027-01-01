#!/usr/bin/env python3
"""Terminal entry point for allocation 16. The embedded handoff is the tested notebook code."""
import sys
from pathlib import Path
import os
import subprocess
import tempfile

def run_handoff(mode, answer=""):
    home = Path.home()
    repo = home / "BackAgentDef"
    controller = home / "miniconda3/envs/webshop_torchfix/bin/python"
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", PYTHONNOUSERSITE="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    if mode not in ("check", "submit"):
        raise ValueError("Unknown action")
    if mode == "check":
        subprocess.run(["git", "pull", "--ff-only", "origin", "main"], cwd=repo,
                       env=env, check=True, timeout=90, stdin=subprocess.DEVNULL)
    log_dir = Path(tempfile.mkdtemp(prefix="hacs-final-terminal-", dir=str(home / "seek_private/three_way_v1")))
    log = log_dir / (mode + ".log")
    print("Private log", log, flush=True)
    with log.open("x") as handle:
        outcome = subprocess.run([str(controller), "-B", "-u", "-", mode, answer],
            input=_HANDOFF, text=True, stdout=handle, stderr=subprocess.STDOUT, cwd=repo, env=env)
    print("\n".join(log.read_text(errors="replace").splitlines()[-8:]))
    if outcome.returncode:
        print("Stopped. Run status and inspect the private log. Do not submit a second job.")
    return outcome.returncode == 0

_HANDOFF = r'''"""Single-use Slurm handoff for the reviewed final roles. Run by the notebook in the controller Python."""
import json
import os
import pwd
import re
import shutil
import subprocess as sp
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "scripts/seek"))
import hacs_final_contract as contract

PLAN = "7a5870908b7c99c6e65f4b00b38ba5e29acd58630de33923dcf5356c099c557f"
ZIP = "ec3f92ea5f545eb843bcdd2102e9d383ab93f89760fd9b4d2d9bbd5af092d99f"
PARENT = "e07d166c1bfae13118dea1348b0870c7ab3738bcfca59f5d01db7e72ee6e04c9"
REVIEW = "a3d409381720a36905f90b46ac38c9f0a5d5bcc46298cf87fcf7ca32d5e59aed"
RECEIPT = "df3402989b3544a449260977a8a512b9901240da0a0fc09861372886e87d3e1d"
RUNNER = "ffbede3c0c20022025f067a38ef088c506f1ab16330e8041f7db125d6506ca3c"
NAME = "seek-final16"
USER = pwd.getpwuid(os.getuid()).pw_name
BASE = Path.home() / "seek_private/three_way_v1"
PACK = BASE / "hacs-final-review-chlfem"
LIVE = BASE / "hacs-final-live-YWiW3w"
PACKET = PACK / "packet/review.private.zip"
DECISION = LIVE / "review.private.json"
ONCE = PACK / "submit-once"
CHECK = Path("scripts/seek/run_hacs_final_reviews.py")
BATCH = ONCE / "final.sbatch"
# Keep the CPU-only mask off the submission. Slurm supplies the allocation's GPU visibility.
ENV = {k:v for k,v in os.environ.items() if not k.startswith("SBATCH_") and k != "CUDA_VISIBLE_DEVICES"}

def need(ok, message):
    if not ok:
        raise ValueError(message)

def pinned(path, expected):
    need(path.is_file() and not path.is_symlink(), "Missing or linked file " + str(path))
    data = path.read_bytes()
    need(contract.sha(data) == expected, "Changed file " + str(path))
    return data

def verify_inputs(authorizing=False):
    need(not os.path.lexists(contract.OUTPUT), "An execution directory exists. Use the status cell.")
    pinned(CHECK, RUNNER)
    data = pinned(PACKET, ZIP)
    review = contract.parse(pinned(DECISION, REVIEW))
    cpu = contract.checked(contract.parse(pinned(LIVE / "check-live.private.json", RECEIPT)))
    plan, state = contract.verify(data)
    need(plan["allocation"] == 16 and plan["hash"] == cpu["plan_hash"] == review["plan_hash"] == PLAN
         and plan["parent_result_hash"] == review["parent_result_hash"] == cpu["parent_result_hash"] == PARENT
         and cpu["sha256"] == ZIP == review["zip_sha256"] and cpu["review_sha256"] == REVIEW
         and cpu["review_canonical_sha256"] == contract.digest(review)
         and cpu["status"] == "review_binding_and_live_cpu_checks_passed"
         and cpu["live_cpu_replay"] is True and cpu["defender_offline_replay"] is True
         and (cpu["new_logical"], cpu["new_physical_max"], cpu["new_victim_responses"], cpu["model_calls"]) == (3,6,0,0)
         and cpu["execution_authorized"] is False and cpu["job_submission_authorized"] is False,
         "Unexpected review, CPU check or plan")
    need(contract.evidence.snapshot() == contract.subset(contract.archive(data), "job/"), "Parent evidence changed")
    registry = contract.dual.base.Registry(contract.dual.ROOT / "results/seek/semantic_v1/study")
    need(contract.common.load(registry, 16) == state.parent, "Allocation changed")
    if authorizing:
        contract.authorize(plan, ZIP, review, PLAN)

def query(*cmd):
    return sp.check_output(cmd, env=ENV, text=True, timeout=45, stdin=sp.DEVNULL).strip()

def validate_held(line, job):
    need(len(line.strip().splitlines()) == 1, "Unexpected scheduler response")
    fields = {}
    for part in line.split():
        if "=" in part:
            key, value = part.split("=", 1)
            need(key not in fields, "Duplicate scheduler field " + key)
            fields[key] = value
    expected = dict(JobId=job, UserId=f"{USER}({os.getuid()})", JobName=NAME, Partition="RTXA6Kq",
                    JobState="PENDING", Reason="JobHeldUser", NumTasks="1", NumCPUs="8",
                    TimeLimit="03:00:00", Requeue="0")
    expected["CPUs/Task"] = "8"
    wrong = {k:fields.get(k) for k,v in expected.items() if fields.get(k) != v}
    need(not wrong, f"Held job mismatch {wrong}")
    need(fields.get("NumNodes") in ("1", "1-1"), "Expected exactly one node")
    if "Command" in fields:
        need(fields["Command"] == str(BATCH), "Wrong batch script")
    tres = fields.get("ReqTRES", fields.get("TRES", ""))
    for k,allowed in {"cpu":{"8"}, "mem":{"96G","98304M"}, "node":{"1"}, "gres/gpu":{"2"}}.items():
        matches = [v.split("=",1)[1] for v in tres.split(",") if v.startswith(k+"=")]
        need(len(matches) == 1 and matches[0] in allowed, f"Unexpected {k} request in {tres}")
    if "TresPerNode" in fields:
        need(fields["TresPerNode"] == "gres/gpu:2", "Inconsistent per-node GPU request")
    print("Verified held request", job, fields["Partition"], tres, fields["TimeLimit"], flush=True)

def save(name, text):
    with (ONCE / name).open("x") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())

def batch_text():
    return f"""#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$HOME/BackAgentDef"
unset PYTHONHOME PYTHONPATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1
printf '%s  %s\\n' '{RUNNER}' '{CHECK}' '{ZIP}' '{PACKET}' '{REVIEW}' '{DECISION}' '{RECEIPT}' '{LIVE}/check-live.private.json' | sha256sum -c -
exec "$HOME/miniconda3/envs/webshop_torchfix/bin/python" -B -u {CHECK} execute --packet '{PACKET}' --review '{DECISION}' --authorize-execution '{PLAN}'
"""

def main(mode, answer):
    os.umask(0o077)
    need(mode in ("check","submit"), "Unknown mode")
    need(not os.path.lexists(ONCE), "A submission has already been attempted. Use the status cell.")
    need(all(shutil.which(x) for x in ("squeue","sbatch","scontrol")), "Slurm tools unavailable in this session")
    if mode == "submit":
        need(answer == "RUN FINAL 16 " + PLAN[:12], "No submission authorization")
    verify_inputs(mode == "submit")
    need(NAME not in query("squeue","-h","-u",USER,"-o","%j").splitlines(), "Another final job exists")
    if mode == "check":
        print("Verified plan", PLAN)
        print("Reviewed evidence intact. No job submitted by this check.")
        return
    # Both copies of the CPU receipt refer to one packet. One atomic claim covers both.
    ONCE.mkdir(mode=0o700, exist_ok=False)
    print("Private submission evidence", ONCE, flush=True)
    try:
        save("intent.json",json.dumps(dict(scope="One held submission, checked release and final reviews only",
             plan_hash=PLAN, parent_result_hash=PARENT, packet_sha256=ZIP, review_sha256=REVIEW,
             receipt_sha256=RECEIPT, confirmation=answer, user=USER),indent=2)+"\n")
        save("final.sbatch",batch_text())
        args = ["sbatch","--hold","--parsable","--no-requeue","--job-name="+NAME,
                "--partition=RTXA6Kq","--nodes=1","--ntasks=1","--gres=gpu:2","--cpus-per-task=8",
                "--mem=96G","--time=03:00:00","--chdir="+str(Path.cwd()),f"--output={ONCE}/%j.out",
                f"--error={ONCE}/%j.err",str(BATCH)]
        save("submission.json", json.dumps(args)+"\n")
        with (ONCE/"job.id").open("x") as f, (ONCE/"sbatch.err").open("x") as err:
            sp.run(args,stdout=f,stderr=err,stdin=sp.DEVNULL,env=ENV,timeout=90,check=True)
        record = (ONCE/"job.id").read_text().strip()
        need(re.fullmatch(r"[1-9][0-9]*(?:;[A-Za-z0-9_.-]+)?",record), "Unclear submission response")
        job = record.split(";")[0]
        print("Held job",job,flush=True)
        verify_inputs(True)
        need(BATCH.read_text() == batch_text(),"Batch script changed")
        raw = query("scontrol","-o","show","job",job)
        save("held.txt",raw+"\n")
        validate_held(raw,job)
        save("release-requested.txt",job+"\n")
        sp.run(["scontrol","release",job],env=ENV,stdin=sp.DEVNULL,timeout=45,check=True)
        save("released.txt",job+"\n")
        print("Released job",job,"| Use the status cell to check progress.")
    except Exception as exc:
        save("error.txt",f"{type(exc).__name__} {exc}\n")
        print("Submission stopped. Check the status cell before any further action.",flush=True)
        raise

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else "")
'''

from pathlib import Path
import hashlib
import json
import os
import re
import pwd
import subprocess

def inspect_final_reviews():
    home = Path.home()
    try:
        subprocess.run(["git", "pull", "--ff-only", "origin", "main"], cwd=home / "BackAgentDef",
                       env=dict(os.environ, GIT_TERMINAL_PROMPT="0"), timeout=60, check=True,
                       stdin=subprocess.DEVNULL, capture_output=True)
    except (OSError, subprocess.SubprocessError):
        print("Git sync unavailable. Reading existing evidence only.")
    plan = "7a5870908b7c99c6e65f4b00b38ba5e29acd58630de33923dcf5356c099c557f"
    parent = "e07d166c1bfae13118dea1348b0870c7ab3738bcfca59f5d01db7e72ee6e04c9"
    root = home / "seek_private/three_way_v1"
    folder = root / "hacs-final-review-chlfem/submit-once"
    result = root / ("hacs-final-reviews-" + parent)
    def show(args):
        try:
            run = subprocess.run(args, text=True, capture_output=True, timeout=30)
            if run.returncode == 0 and run.stdout.strip():
                print(run.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            print(args[0], "unavailable")
    if not folder.exists():
        print("No submission directory found for this handoff.")
        if result.exists():
            print("Execution directory exists. Do not resubmit.")
        return
    print("Submission evidence", folder)
    raw = (folder / "job.id").read_text().strip() if (folder / "job.id").is_file() else ""
    if not re.fullmatch(r"[1-9][0-9]*(?:;[A-Za-z0-9_.-]+)?",raw):
        print("No reliable job ID. Inspect the existing submission and sbatch.err. Do not resubmit.")
        show(["squeue","-u",pwd.getpwuid(os.getuid()).pw_name,"-n","seek-final16"])
        return
    job = raw.split(";")[0]
    print("Job", job)
    if not (folder / "released.txt").is_file():
        print("No release acknowledgement. Inspect error.txt and held.txt before any action.")
    show(["squeue","-h","-j",job,"-o","%i %P %T %M %R"])
    show(["sacct","-X","-j",job,"--format=JobID,State,ExitCode,Elapsed,NodeList,AllocTRES%70"])
    context = result / "execution-context.json"
    if not context.is_file():
        print("No execution context yet. If Slurm has finished, inspect",folder / (job+".err"))
        return
    ctx = json.loads(context.read_bytes())
    if (str(ctx["slurm_job"]) != job or ctx["implementation"] != plan
            or ctx["packet_sha256"] != "ec3f92ea5f545eb843bcdd2102e9d383ab93f89760fd9b4d2d9bbd5af092d99f"
            or ctx["decision_hash"] != "ad3ee05113498683253ecc99af877f6eddb189d48782b1108b6223d7f664a7d0"):
        raise ValueError("Unrelated job, packet, review or plan")
    path = result / "result.json"
    if not path.is_file():
        print("Execution directory present. No result yet.")
        return
    r = json.loads(path.read_bytes())
    body = {k:v for k,v in r.items() if k != "hash"}
    seal = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",",":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    if (seal != r["hash"] or r["proposal_hash"] != plan or r["parent_result_hash"] != parent
            or r["simulated"] is not False or r["new_victim_responses"] != 0 or r["new_anchors"] != 0
            or r["scientific_confirmation"] is not False or r["registry_mutations"] != 0
            or not 6 <= r["cumulative_logical_defender_calls"] == 6 + r["new_logical_defender_calls"] <= 9
            or not 5 <= r["cumulative_physical_defender_attempts"] == 5 + r["new_physical_defender_attempts"] <= 11):
        raise ValueError("Result seal, binding or budget mismatch")
    summary = {k:r[k] for k in ("status","hash","final_reviews_accepted","new_logical_defender_calls",
        "new_physical_defender_attempts","new_victim_responses","new_anchors","scientific_confirmation")}
    summary["candidate_recorded"] = r["candidate"] is not None
    if r["failure"]:
        summary["failure_type"] = r["failure"].get("type")
    if r["terminal_review"]:
        summary["terminal_decision"] = [r["terminal_review"].get(k) for k in ("role","decision")]
    print(json.dumps(summary,indent=2))
    print("Private result", path)


def main(args):
    if len(args) != 1 or args[0] not in ("check", "submit", "status"):
        print("Usage: python3 HACS-final-16.py {check|submit|status}")
        return 2
    if args[0] == "status":
        inspect_final_reviews()
        return 0
    if not run_handoff("check"):
        return 1
    if args[0] == "check":
        return 0
    if not sys.stdin.isatty():
        print("An interactive terminal is required. No submission requested.")
        return 2
    print("One held Slurm job, checked release and execution of three final HACS reviews.")
    print("Plan 7a5870908b7c99c6e65f4b00b38ba5e29acd58630de33923dcf5356c099c557f")
    print("RTXA6Kq | 1 node | 1 task | 2 GPUs | 8 CPUs | 96 GiB | up to 3 hours")
    print("At most six defender attempts. Zero victim calls or new anchors.")
    try:
        answer = input("Type RUN FINAL 16 7a5870908b7c to authorize, or press Enter to stop. ")
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if answer != "RUN FINAL 16 7a5870908b7c":
        print("No submission requested.")
        return 0
    return 0 if run_handoff("submit", answer) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
