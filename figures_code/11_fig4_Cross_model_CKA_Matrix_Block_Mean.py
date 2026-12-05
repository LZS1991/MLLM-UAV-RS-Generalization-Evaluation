# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
from paths import PAPER_DATA_DIR, MANUSCRIPT_DIR, LEGACY_MANUSCRIPT_DIR
from result_saver import save_both
import os.path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from utils.config import Config
from utils.palette import get_cmap, journal_style

config = Config()

# ===================== 1. Original core logic =====================
paper_data_path = os.path.join(PAPER_DATA_DIR, "cross_model_cka_matrix")
# Iterate over all CSV files in the folder
for csv_file in [f for f in os.listdir(paper_data_path) if f.startswith('01_CKA_Matrix_') and f.endswith('.csv')]:
    # Read file names from csv_file without extensions
    model_name = os.path.splitext(csv_file)[0]
    # Load 32×32 cross-model CKA matrix
    cka_matrix_path = os.path.join(paper_data_path, csv_file)
    cka_df = pd.read_csv(cka_matrix_path, index_col=0)
    print(f"CKA matrix shape: {cka_df.shape}")

    # Model group mapping (Paradigm × Domain)
    group_mapping = {
        # SS-Discriminative + NaturalScene
        'DINOv3-ViT-Base-lvd1689m': 'SS-Disc(N)',
        'DINOv3-ViT-Large-lvd1689m': 'SS-Disc(N)',
        # SS-Discriminative + RemoteSensing
        'DINOv3-ViT-Large-sat493m': 'SS-Disc(RS)',
        'RSP-RN-50': 'SS-Disc(RS)',
        'RSP-Swin-T': 'SS-Disc(RS)',
        'RSP-VitAEv2-S': 'SS-Disc(RS)',
        # MIM + NaturalScene
        'microsoft-beit-base': 'MIM(N)',
        'microsoft-beit-large': 'MIM(N)',
        'timm-eva02-base': 'MIM(N)',
        'timm-eva02-large': 'MIM(N)',
        'facebook-vit-mae-base': 'MIM(N)',
        'facebook-vit-mae-large': 'MIM(N)',
        # MIM + RemoteSensing
        'SelectiveMAE-ViT-Base-4M': 'MIM(RS)',
        'SelectiveMAE-ViT-Base-13M': 'MIM(RS)',
        'SelectiveMAE-ViT-Large-4M': 'MIM(RS)',
        'SelectiveMAE-ViT-Large-13M': 'MIM(RS)',
        'SatMAEPP_rgb': 'MIM(RS)',
        # Supervised + NaturalScene
        'google-vit-base': 'Sup(N)',
        'google-vit-large': 'Sup(N)',
        'facebook-convnext-base': 'Sup(N)',
        'facebook-convnext-large': 'Sup(N)',
        'microsoft-swinv2-base': 'Sup(N)',
        'microsoft-swinv2-large': 'Sup(N)',
        'timm-deit3_base': 'Sup(N)',
        'timm-deit3_large': 'Sup(N)',
        # Supervised Remote Sensing (Sentinel2 / Aerial)
        'Sentinel2_SwinB_SI_RGB': 'Sup(RS)',
        'Sentinel2_SwinB_MI_RGB': 'Sup(RS)',
        'Aerial_SwinB_SI': 'Sup(Aer)',
        'Aerial_SwinB_MI': 'Sup(Aer)',
        # Special GFM/MTP clusters
        'GFM_SwinB': 'MIM(RS-GFM)',
        'MTP_ViT_B_RVSA': 'Sup(RS-MTP)',
        'MTP_ViT_L_RVSA': 'Sup(RS-MTP)',
    }

    # Check unmapped models
    matrix_models = set(cka_df.columns)
    missing = matrix_models - set(group_mapping.keys())
    if missing:
        print(f"[WARNING] Unmapped models: {missing}")

    # Fixed group display order
    group_order = [
        'SS-Disc(N)', 'SS-Disc(RS)', 'MIM(N)', 'MIM(RS)',
        'Sup(N)', 'Sup(RS)', 'Sup(Aer)', 'MIM(RS-GFM)', 'Sup(RS-MTP)'
    ]

    # Calculate block mean CKA matrix
    n_groups = len(group_order)
    block_means = np.full((n_groups, n_groups), np.nan)

    for i, g_a in enumerate(group_order):
        models_a = [m for m in matrix_models if group_mapping.get(m) == g_a]
        for j, g_b in enumerate(group_order):
            models_b = [m for m in matrix_models if group_mapping.get(m) == g_b]
            sub_matrix = cka_df.loc[models_a, models_b]

            if g_a == g_b:
                # Intra-group: exclude diagonal self-pairs, average upper triangle
                vals = []
                for mi_idx, mi in enumerate(models_a):
                    for mj in models_b[mi_idx + 1:]:
                        vals.append(sub_matrix.loc[mi, mj])
                block_means[i, j] = np.mean(vals) if vals else np.nan
            else:
                # Inter-group: average all cross pairs
                block_means[i, j] = sub_matrix.values.flatten().mean()

    # Convert to DataFrame for output
    block_df = pd.DataFrame(block_means, index=group_order, columns=group_order)
    print("\n========== Intra/Inter Paradigm Block Mean CKA Matrix (AID Dataset) ==========")
    print(block_df.round(3).to_string())

    # ===================== 2. Confusion Matrix-Style Heatmap (All English Labels) =====================
    # Remove Chinese font config, use default English font
    plt.figure(figsize=(6.6, 5.5))

    # Draw heatmap
    # MIM(RS-GFM) has no within-group pairs; its diagonal cell is NaN and left blank.
    # Marking this cell n/a drops three-decimal formatting in seaborn, so it is kept.
    sns.heatmap(
        block_df.round(3),
        annot=True,
        fmt='.3f',
        cmap=get_cmap('sequential_pos'),
        cbar=True,
        square=True,
        linewidths=0.5,
        annot_kws={'size': 9}
    )

    # All English text labels
    ds_label = 'AID' if 'AID' in model_name else model_name
    plt.title('Block-mean linear CKA between model groups, {}'.format(ds_label), fontsize=10, pad=20)
    plt.xlabel('Target Model Group', fontsize=10)
    plt.ylabel('Source Model Group', fontsize=10)

    # Tick label rotation
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)

    # Layout adjust & save figure
    plt.tight_layout()
    save_both(plt, './result/CKA_Block_Mean_Confusion_Matrix_{}.png'.format(model_name), dpi=config.DPI, bbox_inches='tight', pad_inches=0.05)
    plt.close()