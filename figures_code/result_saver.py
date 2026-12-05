# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
"""统一出图保存器。

所有绘图脚本通过本模块保存结果，输出统一写入项目根目录下 result/，
每张图同时生成 JPG 和 PDF 两个版本，DPI 不低于 1200。

用法：
    from result_saver import save_both
    save_both(fig_or_plt, original_path, **savefig_kwargs)

original_path 仅用于取文件名（不含目录与扩展名），原目录被忽略。
"""
from pathlib import Path

RESULT_DIR = Path(__file__).resolve().parent.parent / "result"
MIN_DPI = 1200


def save_both(target, path, **kwargs):
    """把当前图保存到 result/<name>.jpg 与 result/<name>.pdf。

    target : matplotlib Figure 对象或 pyplot 模块（原 savefig 的调用者）。
    path   : 原脚本中的输出路径，仅取其文件名主干。
    kwargs : 透传给 matplotlib savefig 的参数；dpi 会被抬升到 >= MIN_DPI。
    """
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(str(path)).stem
    kwargs = dict(kwargs)
    kwargs.pop("format", None)
    pil_kwargs = kwargs.pop("pil_kwargs", None)
    if pil_kwargs is None:
        pil_kwargs = {"quality": 95}
    dpi = int(kwargs.pop("dpi", MIN_DPI) or MIN_DPI)
    dpi = max(dpi, MIN_DPI)

    jpg_path = RESULT_DIR / (stem + ".jpg")
    pdf_path = RESULT_DIR / (stem + ".pdf")

    target.savefig(jpg_path, dpi=dpi, format="jpg", pil_kwargs=pil_kwargs, **kwargs)
    target.savefig(pdf_path, dpi=dpi, format="pdf", **kwargs)
    return jpg_path
