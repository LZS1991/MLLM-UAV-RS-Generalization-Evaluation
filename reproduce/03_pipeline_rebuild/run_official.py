# -*- coding: utf-8 -*-
"""Run one of the archived pipeline scripts with configuration overrides.

The archived scripts read every path from `utils.config.Config` and offer no
command-line interface. This runner patches the Config class in place and then
executes the target script as __main__, so the script runs unmodified while
reading the unified feature directory and writing into the revision output
directory.

Example
-------
python run_official.py \
    --script 07_Step4_02_image_retrieval_evaluation.py \
    --set vfm_feature_cache_dir_cls=<out>/features_unified \
    --set RESULT_DIR=<out>/_official

Anything passed with --set is applied as a class attribute on Config, which is
how the archived scripts resolve their paths.
"""
from __future__ import annotations

import os
import runpy
import sys


def main(argv):
    import argparse
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--script", required=True,
                   help="path to the archived script, relative to the project root")
    p.add_argument("--set", action="append", default=[],
                   help="KEY=VALUE config override, repeatable")
    p.add_argument("--project-root", default=None,
                   help="project root that holds the utils package "
                        "(default: two levels above this file)")
    args = p.parse_args(argv)

    root = args.project_root or os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))
    if root not in sys.path:
        sys.path.insert(0, root)
    os.chdir(root)

    import utils.config as cfgmod

    overrides = {}
    for kv in args.set:
        if "=" not in kv:
            raise SystemExit("--set expects KEY=VALUE, got %r" % kv)
        k, v = kv.split("=", 1)
        overrides[k.strip()] = v.strip()

    base = cfgmod.Config

    class PatchedConfig(base):
        pass

    for k, v in overrides.items():
        setattr(PatchedConfig, k, v)
        print("[run_official] Config.%s = %s" % (k, v))

    cfgmod.Config = PatchedConfig

    script = args.script
    if not os.path.isabs(script):
        script = os.path.join(root, script)
    if not os.path.isfile(script):
        raise SystemExit("script not found: %s" % script)

    print("[run_official] executing %s" % script)
    runpy.run_path(script, run_name="__main__")
    print("[run_official] finished")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
