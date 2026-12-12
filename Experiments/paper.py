#!/usr/bin/env python3
"""Run the short paper's experiments. Configuration paths are relative to Experiments."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

from ejor.data import ROOT, audit, prepare
from ejor.study import STUDIES, execute, load_config, plan, safe_output, validate


class Tee:
    def __init__(self,*streams): self.streams=streams
    def write(self,value):
        for stream in self.streams: stream.write(value); stream.flush()
    def flush(self):
        for stream in self.streams: stream.flush()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/ejor_publication.json")
    sub=parser.add_subparsers(dest="command",required=True)
    for name in ["prepare","audit","plan"]: sub.add_parser(name)
    run=sub.add_parser("run")
    run.add_argument("--study",choices=STUDIES,required=True)
    run.add_argument("--output",type=Path)
    run.add_argument("--resume",action="store_true")
    run.add_argument("--limit",type=int)
    run.add_argument("--max-n",type=int)
    run.add_argument("--names",nargs="+")
    sub.add_parser("validate").add_argument("directory", type=Path)
    args=parser.parse_args(); config=load_config(args.config)
    if args.command=="prepare": result=prepare(config,args.config)
    elif args.command=="audit": result=audit(config)
    elif args.command=="plan": result=plan(config)
    elif args.command=="validate": result=validate(args.directory)
    else:
        destination = safe_output(args.output or ROOT / config["output"] / args.study)
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / "console.log").open("a") as log, redirect_stdout(Tee(sys.stdout, log)):
            result = execute(args.config, args.study, destination, args.resume,
                             args.limit, args.max_n, args.names)
    print(json.dumps(result,indent=2,default=str))
    return 1 if result.get("failed") or result.get("failures") else 0


if __name__=="__main__":
    try: sys.exit(main())
    except (ValueError,RuntimeError,OSError,AssertionError) as error:
        print(f"Error: {error}",file=sys.stderr); sys.exit(2)
