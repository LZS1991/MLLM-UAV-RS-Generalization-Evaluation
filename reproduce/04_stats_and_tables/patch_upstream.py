# -*- coding: utf-8 -*-
"""patch_upstream.py -- fix the two loaders and one broken flag in the upstream scripts.

Three of the four remaining off-machine tasks cannot run as the upstream code
stands.  This script applies the minimal edits, with a backup, and refuses to
write anything unless every anchor matches exactly.

    python patch_upstream.py            # dry run: show what would change
    python patch_upstream.py --apply    # write, with .bak_r21 backups

What it fixes
-------------
00_Step1_VFM_detection_extraction_features.py
    L100-102  GFM is built with init_rsp_model, i.e. the RSP loader, on a Swin-B
              checkpoint.  Replaced by the verified constructor in
              01_extraction_audit/common._load_gfm (strict key check, zero missing
              backbone keys).  The pooling call is left untouched.
    L124-127  MTP is constructed without init_weights() -- RVSA_MTP.__init__ only
              random-initialises -- and without eval(), which leaves
              drop_path_rate=0.3 active.  Two lines added.

00_Step1_VFM_classification_extraction_multi_scale_features.py
    L206-208  same GFM defect, plus out_indices in the pooling call.
    L230-233  same MTP defect.

10_Combined_Fixes_Frechet_MLRSNet_Retrieval.py
    L776-777  --skip_frechet and --skip_mlrsnet are store_true with default=True,
              so they are always True and Part A / Part B are unreachable.
              Replaced by opt-in --run_frechet / --run_mlrsnet, and the two
              guards updated.

Not touched: 06_Step1/06_Step2 CKA scripts.  They z-score every model
(`StandardScaler`), which is the archived 06_Step1 variant and is *not* the
published matrix.  The published matrix comes from
`03_pipeline_rebuild/step3_cka.py`, whose --standardize flag is off by default and
which refuses to run when a re-extracted checkpoint resolves to the archived
cache.  Use that one.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

GFM_NEW = '''    elif "gfm" in model_key.lower():
# GFM 为 Swin-B 检查点，按官方 config 构造。
# init_rsp_model（RSP 加载器）与主干权重不匹配。
        import importlib.util as _ilu
        _fp = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "01_extraction_audit", "common.py")
        _spec = _ilu.spec_from_file_location("_fixed_common", _fp)
        _fc = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_fc)
        model = _fc.load(model_key).model.to(device).eval()
        extract_fn = lambda imgs: rsp_extract_features(model, imgs%s)'''


def gfm_old(pool_extra):
    return ('    elif "gfm" in model_key.lower():\n'
            '        model = init_rsp_model(TORCH_WEIGHTS_PATH, model_name, IMAGE_SIZE, device)\n'
            '        extract_fn = lambda imgs: rsp_extract_features(model, imgs%s)'
            % pool_extra)


def mtp_old(pool_extra):
    return ('    elif "mtp_vit" in model_key.lower():\n'
            '        model, _ = init_mtp_vit_model(TORCH_WEIGHTS_PATH, model_name, device%s)\n'
            '        model = model.to(device)\n'
            '        extract_fn = lambda imgs: rsp_extract_features(model, imgs%s)'
            % (pool_extra, pool_extra))


def mtp_new(pool_extra):
    return ('    elif "mtp_vit" in model_key.lower():\n'
            '        model, _ = init_mtp_vit_model(TORCH_WEIGHTS_PATH, model_name, device%s)\n'
            '        model = model.to(device)\n'
            '        # 修正：RVSA_MTP.__init__ 只做随机初始化，从不调用自身 init_weights()，\n'
            '        #       ckpt 里的权重一个都没进模型；且 drop_path_rate=0.3 必须 eval()。\n'
            '        model.init_weights()\n'
            '        model.eval()\n'
            '        extract_fn = lambda imgs: rsp_extract_features(model, imgs%s)'
            % (pool_extra, pool_extra))


DET = os.path.join(ROOT, "00_Step1_VFM_detection_extraction_features.py")
MS = os.path.join(ROOT, "00_Step1_VFM_classification_extraction_multi_scale_features.py")
COMB = os.path.join(ROOT, "10_Combined_Fixes_Frechet_MLRSNet_Retrieval.py")

PATCHES = [
    (DET, "GFM loader (L100-102)", gfm_old(""), GFM_NEW % ""),
    (DET, "MTP init/eval (L124-127)", mtp_old(""), mtp_new("")),
    (MS, "GFM loader (L206-208)", gfm_old(", out_indices"), GFM_NEW % ", out_indices"),
    (MS, "MTP init/eval (L230-233)", mtp_old(", out_indices"), mtp_new(", out_indices")),
    (COMB, "flag --skip_frechet (L776)",
     '    parser.add_argument("--skip_frechet", action="store_true", default=True)',
     '    parser.add_argument("--run_frechet", action="store_true",\n'
     '                        help="run Part A (Frechet recount); off by default")'),
    (COMB, "flag --skip_mlrsnet (L777)",
     '    parser.add_argument("--skip_mlrsnet", action="store_true", default=True)',
     '    parser.add_argument("--run_mlrsnet", action="store_true",\n'
     '                        help="run Part B (MLRSNet multi-label); off by default")'),
    (COMB, "guard Part A (L795)", "    if not args.skip_frechet:",
     "    if args.run_frechet:"),
    (COMB, "guard Part B (L814)", "    if not args.skip_mlrsnet:",
     "    if args.run_mlrsnet:"),
    # Part C builds a dense (115162 x 268366) cosine matrix and asks for 115 GiB;
    # it also duplicates the group-split audit that s6_grouped_split.py already
    # does from the directory layout.  Opt-in, like the other two parts.
    (COMB, "flag --skip_retrieval",
     '    parser.add_argument("--skip_retrieval", action="store_true")',
     '    parser.add_argument("--run_retrieval", action="store_true", '
     'help="run Part C (retrieval split audit); OOMs on the tall validation sets")'),
    (COMB, "guard Part C", "    if not args.skip_retrieval:",
     "    if args.run_retrieval:"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    by_file = {}
    eol_of = {}
    touched = set()
    for path, label, old, new in PATCHES:
        if not os.path.isfile(path):
            print("MISSING FILE:", path)
            return 2
        if path not in by_file:
            # read once per file and accumulate: re-reading inside the loop
            # would let the last patch of a file overwrite the earlier ones
            raw = open(path, "rb").read()
            uniform_crlf = raw.count(b"\r\n") == raw.count(b"\n") > 0
            eol_of[path] = "\r\n" if uniform_crlf else "\n"
            by_file[path] = raw.decode("utf-8").replace("\r\n", "\n")
        t = by_file[path]
        if new in t:
            print("ALREADY  %-52s %s" % (os.path.basename(path), label))
            continue
        if old not in t:
            print("MISS     %-52s %s  (anchor not found, nothing written)"
                  % (os.path.basename(path), label))
            return 2
        t = t.replace(old, new, 1)
        by_file[path] = t
        touched.add(path)
        print("PATCH    %-52s %s" % (os.path.basename(path), label))

    if not touched:
        print("\nnothing to do")
        return 0
    if not args.apply:
        print("\ndry run: %d file(s) would change; rerun with --apply"
              % len(touched))
        for path in sorted(touched):
            print("  -", path)
        return 0

    by_file = {p: by_file[p] for p in touched}
    failed = []
    for path, t in by_file.items():
        bak = path + ".bak_r21"
        if not os.path.isfile(bak):
            shutil.copy2(path, bak)
        eol = eol_of[path]
        out = t.replace("\n", eol) if eol != "\n" else t
        open(path, "wb").write(out.encode("utf-8"))

        # read back: a write that reports success but leaves the old text in
        # place is the failure mode this check exists for
        back = open(path, "rb").read().decode("utf-8").replace("\r\n", "\n")
        want = [new_ for p_, _l, _o, new_ in PATCHES if p_ == path]
        ok = all(w in back for w in want)
        if ok:
            print("wrote %-52s (backup .bak_r21, EOL %r, read-back OK)"
                  % (os.path.basename(path), eol))
        else:
            failed.append(path)
            print("WRITE FAILED %-42s read-back does not contain the patch"
                  % os.path.basename(path))

    if failed:
        for path in failed:
            bak = path + ".bak_r21"
            if os.path.isfile(bak):
                shutil.copy2(bak, path)
                print("restored", os.path.basename(path), "from .bak_r21")
        return 1

    print("""
After patching, verify in this order
  1. smoke test, 5 crops, 1 class, before touching the full run:
       python 00_Step1_VFM_detection_extraction_features.py --smoke
     (add a --smoke path yourself, or simply point DATASET_DIR at a 5-image copy)
  2. back up the target cache directories first: both extraction scripts write
     in place (…_detection_extraction_features/, …_multi_scale_features/).
  3. full object-crop run, then compare max|new - archived| per checkpoint;
     GFM should move a lot, Sentinel2 should not move at all.
  4. python s9 --apply is NOT needed; instead rerun s5 --rescore and s6.
""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
