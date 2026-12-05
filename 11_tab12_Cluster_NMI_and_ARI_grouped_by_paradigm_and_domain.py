import os.path

import pandas as pd
import unicodedata
import openpyxl
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

paper_data_path = "F:/03-论文写作/20260501 多模态大模型提取各类图像的能力分析/05_WorkBuddy_Eval/文中表格数据对应关系"

# 1. 读取原始数据
file_path = os.path.join(paper_data_path, 'T12_clustering_metrics_results.csv')
df = pd.read_csv(file_path)

# 2. 拆分均值和标准差
# 定义需要拆分的列
split_columns = ['NMI(mean±std)', 'ARI(mean±std)', 'Silhouette(mean±std)']

# 遍历每一列，拆分均值和标准差
for col in split_columns:
    # 拆分列名，获取指标名称
    metric_name = col.split('(')[0]
    # 拆分均值和标准差
    df[[f'{metric_name}_均值', f'{metric_name}_标准差']] = df[col].str.split('±', expand=True)
    # 转换为数值类型
    df[f'{metric_name}_均值'] = pd.to_numeric(df[f'{metric_name}_均值'])
    df[f'{metric_name}_标准差'] = pd.to_numeric(df[f'{metric_name}_标准差'])

# 移除原始的合并列
df = df.drop(columns=split_columns)

# 3. 生成符合规范的Excel文件
wb = Workbook()
ws = wb.active
ws.title = '聚类指标拆分结果'

# 定义样式
# 标题样式
title_fill = PatternFill('solid', fgColor='003366')
title_font = Font(name='Arial', bold=True, color='FFFFFF', size=14)
center_align = Alignment(horizontal='center', vertical='center')

# 表头样式
header_fill = PatternFill('solid', fgColor='0070C0')
header_font = Font(name='Arial', bold=True, color='FFFFFF', size=11)

# 数据行样式
thin_gray = Side(style='thin', color='D9D9D9')
h_border = Border(bottom=thin_gray)
ZEBRA_BLUE = 'EBF1F8'
WHITE = 'FFFFFF'
data_font = Font(name='Arial', size=11, color='333333')

# 4. 写入标题
ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(df.columns))
title_cell = ws.cell(row=1, column=1, value='聚类指标均值与标准差拆分结果')
title_cell.font = title_font
title_cell.fill = title_fill
title_cell.alignment = center_align
ws.row_dimensions[1].height = 40

# 5. 写入表头
headers = df.columns.tolist()
for col_idx, header in enumerate(headers, 1):
    cell = ws.cell(row=2, column=col_idx, value=header)
    cell.font = header_font
    cell.fill = header_fill
    cell.alignment = center_align
    cell.border = h_border
ws.row_dimensions[2].height = 30

# 6. 写入数据
for row_idx, row_data in enumerate(df.itertuples(index=False), 3):
    # 斑马纹背景
    bg = ZEBRA_BLUE if (row_idx - 3) % 2 == 0 else WHITE
    fill = PatternFill('solid', fgColor=bg)

    for col_idx, value in enumerate(row_data, 1):
        cell = ws.cell(row=row_idx, column=col_idx, value=value)
        cell.font = data_font
        cell.fill = fill
        cell.border = h_border

        # 对齐方式：文本左对齐，数值右对齐，分类居中
        if col_idx <= 3:  # Model、Dataset、Cluster_Num
            cell.alignment = Alignment(horizontal='center', vertical='center')
        else:  # 数值列
            cell.alignment = Alignment(horizontal='right', vertical='center')
            # 数值保留4位小数，与原始数据一致
            cell.number_format = '0.0000'


# 7. 自动调整列宽
def display_width(text):
    return sum(2 if unicodedata.east_asian_width(c) in ('F', 'W') else 1 for c in str(text or ''))


def auto_fit_columns(ws, min_w=8, max_w=50, padding=3):
    for col_idx, col_cells in enumerate(ws.columns, 1):
        letter = get_column_letter(col_idx)
        w = max((display_width(c.value) for c in col_cells
                 if not isinstance(c, openpyxl.cell.cell.MergedCell) and c.value is not None), default=0)
        ws.column_dimensions[letter].width = max(min_w, min(w * 1.1 + padding, max_w))


auto_fit_columns(ws)

# 8. 冻结窗格：冻结前3列和前2行
ws.freeze_panes = 'D3'

# 9. 保存文件
output_path = os.path.join(paper_data_path, 'T12_clustering_metrics_results_new.csv')
wb.save(output_path)

# 10. 验证结果
print("拆分后的数据前10行：")
print(df.head(10))
print(f"\n文件已保存至：{output_path}")
print(f"总数据行数：{len(df)}，总列数：{len(df.columns)}")