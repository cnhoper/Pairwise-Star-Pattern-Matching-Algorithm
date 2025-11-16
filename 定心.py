#星图定心2DPhot
# 指定文件夹路径
import os
import numpy as np
import pandas as pd
from astropy.io import fits
from photutils.detection import DAOStarFinder
from astropy.stats import sigma_clipped_stats
# 指定 FITS 文件路径
folder_path = r'F:\Y\1m镜观测小行星原始资料\近似掩食\平场矫正后\PHA3.4_2017VR12\c8-4'

# 获取所有 FITS 文件
fits_files = [f for f in os.listdir(folder_path) if f.endswith('.fits')]

# 定义星点识别参数
fwhm = 5    # 星点的全宽半最大

# 读取每个 FITS 文件并进行定心
for fits_file in fits_files:
    file_path = os.path.join(folder_path, fits_file)
    with fits.open(file_path) as hdul:
        # 读取图像数据
        image_data = hdul[0].data
        mean, median, std = sigma_clipped_stats(image_data, sigma=3.0)

        # 使用 DAOStarFinder 识别星点
        daofind = DAOStarFinder(fwhm=fwhm, threshold=8.*std)
        stars = daofind(image_data-median)

        # 存储当前图像的结果
        results = []

        # 提取星点坐标并保存
        if stars is not None:
            for star in stars:
                flux = star['flux']
                noise_estimate = np.sqrt(std*2 +  flux)  # 或者使用 std_background
                snr = flux / noise_estimate
                results.append({
                    'Xcentroid': star['xcentroid'],
                    'Ycentroid': star['ycentroid'],
                    'Flux': flux,
                    'SNR': snr
                })

        # 创建 DataFrame 并保存为 CSV
        if results:
            results_df = pd.DataFrame(results)
            output_csv_path = os.path.join(folder_path, '定心结果',f'{fits_file}_star_detection.csv')
            output_dir = os.path.dirname(output_csv_path)
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir, exist_ok=True)
            results_df.to_csv(output_csv_path, index=False)
            print(f"定心结果已保存到 {output_csv_path}")
        else:
            print(f"{fits_file} 没有检测到星点.")
    