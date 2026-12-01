#!/usr/bin/env python3
"""Approved fresh offline CUDA environment installation; import checks only, no GPU work."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from install_isolated_cpu_validation import file_hash, require, clean_environment, ROOT

PREFIX=Path('/dataset/suaq0001/seek-envs/csham-lq-v2-cu124-v1')
LOCK_SHA='d73ec067718e6ae98a23ec3f985b08373180de1e125d6245cd707302de2193c4'
RESOLUTION_SHA='7186a071a94b3d449df3b154ec5ed7e99a1d524f1ce3667b3a7a25e74d23cce2'
RECEIPT_SHA='0f02363953f5a52df70086bc4c4976b2d9d066f7d3296873aff8a946c14dc5ca'


def validate_stage(stage):
    stage=Path(stage)
    for name,h in (('requirements.lock.txt',LOCK_SHA),('resolution.json',RESOLUTION_SHA),('receipt.private.json',RECEIPT_SHA)):
        require(file_hash(stage/name)==h,'reviewed_bytes_changed:'+name)
    receipt=json.loads((stage/'receipt.private.json').read_bytes())
    require(receipt['status']=='cuda_wheels_staged_not_installed','stage_status')
    rows=receipt['artifacts'];require(len(rows)==41,'artifact_count')
    names=set();total=0
    for row in rows:
        name=row['filename']
        require(Path(name).name==name and '\\' not in name and name.endswith('.whl'),'wheel_filename')
        require(name not in names,'duplicate_wheel');names.add(name)
        p=stage/'wheels'/name
        require(p.is_file() and not p.is_symlink(),'wheel_missing_or_symlink')
        require(p.stat().st_size==row['bytes'] and file_hash(p)==row['sha256'],'wheel_bytes_changed:'+name)
        total+=row['bytes']
    require(total==receipt['staged_bytes']==3101467341,'wheel_size_total')
    return receipt


def preflight_authorization(authorized,prefix):
    require(authorized is True,'isolated_cuda_installation_not_authorized')
    require(not prefix.exists() and not prefix.is_symlink(),'prefix_exists_preserve_and_inspect')


def run(stage,output,authorized=False):
    preflight_authorization(authorized,PREFIX)
    require(sys.version_info[:3]==(3,11,14) and platform.system()=='Linux' and platform.machine()=='x86_64','interpreter_platform')
    receipt=validate_stage(stage); stage=Path(stage).resolve()
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False,mode=0o700)
    temp=out/'tmp';temp.mkdir();env=clean_environment(temp)
    commands=[];phase='preflight'
    def command(label,args):
        nonlocal phase
        phase=label;commands.append(dict(stage=label,args=[str(v) for v in args]))
        (out/'commands.json').write_text(json.dumps(commands,indent=2))
        with (out/(label+'.log')).open('x') as log:
            subprocess.run(args,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    try:
        PREFIX.parent.mkdir(parents=True,exist_ok=True);PREFIX.mkdir(mode=0o700)
        command('create-venv',[sys.executable,'-m','venv','--copies',str(PREFIX)])
        python=str(PREFIX/'bin/python')
        command('offline-install',[python,'-I','-m','pip','install','--no-index','--no-cache-dir',
            '--find-links',str(stage/'wheels'),'--only-binary=:all:','--require-hashes','--no-deps',
            '-r',str(stage/'requirements.lock.txt')])
        command('pip-check',[python,'-I','-m','pip','check'])
        command('installed-packages',[python,'-I','-m','pip','list','--format=json'])
        # -I isolates inherited Python paths. Imports only: do not call is_available,
        # device_count, init_process_group, or instantiate any module/optimizer.
        code='''import sys,json
sys.path.insert(0,sys.argv[1])
from check_torch_environment_identity import collect,assess
from prepare_fsdp_candidate import runtime_api
import torch
identity=collect()
assert not assess(identity)['failures'],identity
assert torch.__version__=='2.6.0+cu124'
assert torch.version.cuda=='12.4'
print(json.dumps(dict(identity=identity,runtime_api=runtime_api(),compiled_cuda=torch.version.cuda,
 driver_compatibility_verified=False,cuda_runtime_probed=False,nccl_executed=False,
 model_calls=0,optimizer_steps=0),indent=2))
'''
        command('import-check',[python,'-I','-c',code,str(ROOT/'scripts/seek')])
        installed=json.loads((out/'installed-packages.log').read_text())
        versions={x['name'].lower().replace('_','-'):x['version'] for x in installed}
        require(all(versions.get(x['name'].lower().replace('_','-'))==x['version'] for x in receipt['artifacts']),'installed_version_mismatch')
        report=dict(schema='seek-isolated-cuda-install-v1',status='offline_installation_and_import_checks_passed',
            prefix=str(PREFIX),base_python=sys.executable,python_runtime_reused=True,system_site_packages=False,
            lock_sha256=LOCK_SHA,resolution_sha256=RESOLUTION_SHA,staging_receipt_sha256=RECEIPT_SHA,
            checks={n:file_hash(out/n) for n in ('pip-check.log','installed-packages.log','import-check.log')},
            installed_packages=installed,source_files={str(Path(p).name):file_hash(p) for p in
                (__file__,ROOT/'scripts/seek/install_isolated_cpu_validation.py',ROOT/'scripts/seek/check_torch_environment_identity.py',ROOT/'scripts/seek/prepare_fsdp_candidate.py')},
            installation_authorized=True,authorization_scope='fresh isolated offline CUDA environment; import checks only',
            production_interface_installed=False,downloads=0,model_calls=0,optimizer_steps=0,
            gpu_execution_authorized=False,job_submission_authorized=False,training_authorized=False,
            driver_compatibility_verified=False,resource_feasibility_verified=False)
        (out/'receipt.private.json').write_text(json.dumps(report,indent=2)+'\n')
        return {k:v for k,v in report.items() if k!='installed_packages'}
    except Exception as exc:
        (out/'failure.json').write_text(json.dumps(dict(status='stopped_preserve_partial_environment',
            stage=phase,error=str(exc),prefix=str(PREFIX),training_authorized=False),indent=2)+'\n')
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--staged-dir',required=True);p.add_argument('--output',required=True)
    p.add_argument('--authorize-isolated-installation',action='store_true')
    a=p.parse_args();print(json.dumps(run(a.staged_dir,a.output,a.authorize_isolated_installation),indent=2))
