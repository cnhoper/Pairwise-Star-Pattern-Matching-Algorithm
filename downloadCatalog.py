#下载星表
from astroquery.gaia import Gaia
import pandas as pd
import os

Path = r'F:\Y\1m镜观测小行星原始资料\近似掩食\平场矫正后\3.4_2017VR12\c8-4'

def download_gaia_stars(ra_center, dec_center, radius, output_file=os.path.join(Path,'gaia_stars.csv')):
    """
    下载 Gaia 星表数据，并将指定范围内的星星信息保存到 CSV 文件中。

    参数:
    ra_center (float): 中心点赤经 (单位: 度)
    dec_center (float): 中心点赤纬 (单位: 度)
    radius (float): 半径 (单位: 度)
    output_file (str): 输出的 CSV 文件名
    """
    # 查询 Gaia 数据库
    query = f"""
    SELECT TOP {10000000} source_id, ra, dec, phot_g_mean_mag,parallax,pmra,pmdec
    FROM gaiaedr3.gaia_source
    WHERE CONTAINS(
        POINT('ICRS', ra, dec),
        CIRCLE('ICRS', {ra_center}, {dec_center}, {radius})
    ) = 1
    AND phot_g_mean_mag <= 17
    """

    # 运行查询
    job = Gaia.launch_job(query)
    results = job.get_results()

    # 将结果转换为 DataFrame
    df = results.to_pandas()

    # 将 DataFrame 保存到 CSV 文件
    df.to_csv(output_file, index=False)

    print(f"数据已成功保存到 {output_file}")
# 示例调用
download_gaia_stars(193.197, 46.497, 1)  # 传入赤经、赤纬和半径