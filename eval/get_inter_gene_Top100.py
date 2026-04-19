import pandas as pd
import os

# Set current directory relative path to data folder
current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(current_dir, 'data')

# 读取第一个Excel文件
file1_path = os.path.join(data_dir, "两组基因关联分析_总体结果.xlsx")
# 读取第二个CSV文件
file2_path = os.path.join(data_dir, "all_syndromes_top100_genes_summary", "痰瘀互结证_top100_genes.csv")

if not os.path.exists(file1_path) or not os.path.exists(file2_path):
    print("Files not found. Make sure data is prepared.")
else:
    df1 = pd.read_excel(file1_path)
    df2 = pd.read_csv(file2_path)

    # 处理第一个文件中的基因数据
    print("处理第一个文件的基因数据...")
    intersection_genes = []
    for idx, row in df1.iterrows():
        if pd.notna(row['结果1-交集基因']):
            genes = [gene.strip() for gene in str(row['结果1-交集基因']).split(',')]
            for gene in genes:
                intersection_genes.append({
                    'gene': gene,
                    'Order': row['Order'],
                    'Group1': row['Group1'],
                    'Module_ID': row['Module_ID'],
                    'Group2': row['Group2'],
                    'No. of inter node': row['No. of inter node'],
                    'No. of union node': row['No. of union node'],
                    'No. of overlapped edges': row['No. of overlapped edges'],
                    'P-value of inter node': row['P-value of inter node'],
                    'P-value of inter edge': row['P-value of inter edge'],
                    'P-value of neighbor 1st edge': row['P-value of neighbor 1st edge'],
                    'Sab': row['Sab'],
                    'Sab排序': row['Sab排序'],
                    'Z-score': row['Z-score'],
                    'Z-score排序': row['Z-score排序'],
                    'ASPL': row['ASPL'],
                    'ASPL排序': row['ASPL排序'],
                    '加法结果': row['加法结果'],
                    '基因列表': row['基因列表'],
                    '结果1-交集基因': row['结果1-交集基因']
                })

    # 创建第一个文件的基因DataFrame
    df1_genes = pd.DataFrame(intersection_genes)

    # 获取第二个文件的基因列
    df2_genes = df2[['rank', 'gene', 'similarity_score']].copy()

    print(f"第一个文件中的唯一基因数量: {len(df1_genes)}")
    print(f"第二个文件中的基因数量: {len(df2_genes)}")

    # 找出两个基因列表的交集
    common_genes = pd.merge(df1_genes, df2_genes, on='gene', how='inner')

    print(f"找到的交集基因数量: {len(common_genes)}")

    if len(common_genes) > 0:
        print("交集基因列表:")
        for gene in common_genes['gene'].unique():
            print(f"  - {gene}")
        
        # 保存结果到Excel文件
        output_path = os.path.join(data_dir, "基因交集分析结果.xlsx")
        common_genes.to_excel(output_path, index=False)
        print(f"结果已保存到: {output_path}")
        
    else:
        print("未找到交集基因")

    # 显示一些统计信息
    print(f"\n统计信息:")
    print(f"第一个文件中的模块数量: {df1['Module_ID'].nunique()}")
    print(f"第二个文件中的总基因数: {len(df2)}")
    print(f"第一个文件中的总交集基因数: {len(df1_genes)}")