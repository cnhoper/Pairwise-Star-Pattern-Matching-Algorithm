import numpy as np
import pandas as pd
from astropy.io import fits
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.stats import sigma_clipped_stats
import matplotlib.pyplot as plt
from itertools import combinations
import itertools
from collections import defaultdict, Counter
from scipy.spatial import cKDTree


def generate_combinations(n):
    # 生成从 0 到 n 的组合
    indices = np.arange(n)
    # 使用 NumPy 的广播机制生成所有组合
    combs = np.array(np.meshgrid(indices, indices)).T.reshape(-1, 2)
    return combs[combs[:, 0] < combs[:, 1]]  # 只保留有效的组合

def find_densest_value(data, num_bins=360):
# 计算直方图
    counts, bin_edges = np.histogram(data, bins=num_bins, range=(0, 360))
    # plt.plot(bin_edges[:-1],counts)
    # plt.show()
# 找到点数最多的区间
    max_bin_index = np.argmax(counts)
    densest_bin_start = bin_edges[max_bin_index]
    densest_bin_end = bin_edges[max_bin_index + 1] 
# 返回密度最大的区间的中心值
    densest_value = (densest_bin_start + densest_bin_end) / 2
    return densest_value

def PlateModel_4Const(Xi, Yi, Xc, Yc):
    """
    Plate Model with 4 Constants
    This function calculates the parameters of a plate model using the given coordinates.
    
    Parameters:
    Xi (list or numpy array): X coordinates of the input points
    Yi (list or numpy array): Y coordinates of the input points
    Xc (list or numpy array): X coordinates of the control points
    Yc (list or numpy array): Y coordinates of the control points
    
    Returns:
    dp (numpy array): The calculated parameters of the plate model
    """
    M = np.zeros((4, 4))
    Y = np.zeros((4, 1))
    
    for i in range(len(Xi)):
        tempXi = Xi[i]
        tempYi = Yi[i]
        
        M[0, 0] += tempXi**2 + tempYi**2 + 1e-12
        M[0, 1] += 0
        M[0, 2] += tempXi
        M[0, 3] += tempYi
        
        M[1, 0] += 0
        M[1, 1] += -tempXi**2 - tempYi**2 + 1e-12
        M[1, 2] += tempYi
        M[1, 3] += -tempXi
        
        M[2, 0] += tempXi
        M[2, 1] += -tempYi
        M[2, 2] += 1 + 1e-12
        M[2, 3] += 0
        
        M[3, 0] += tempYi
        M[3, 1] += tempXi
        M[3, 2] += 0
        M[3, 3] += 1 + 1e-12
        
        tempXc = Xc[i]
        tempYc = Yc[i]
        
        Y[0] += tempXi * tempXc + tempYi * tempYc
        Y[1] += tempXc * tempYi - tempYc * tempXi
        Y[2] += tempXc
        Y[3] += tempYc
    
    dp = np.linalg.solve(M, Y)
    return dp

def angular_distance(RA1, Dec1, RA2, Dec2):
    """
    计算两个天体之间的角距离
    参数:
    RA1 : float
        第一个天体的赤经（单位：度）
    Dec1 : float
        第一个天体的赤纬（单位：度）
    RA2 : float
        第二个天体的赤经（单位：度）
    Dec2 : float
        第二个天体的赤纬（单位：度）

    返回:
    distance : float
        两个天体之间的角距离（单位：度）
    """
    
    # 将角度转换为弧度
    RA1 = np.radians(RA1)
    Dec1 = np.radians(Dec1)
    RA2 = np.radians(RA2)
    Dec2 = np.radians(Dec2)

    # 计算角距离
    distance = np.arccos(np.sin(Dec1) * np.sin(Dec2) +
                         np.cos(Dec1) * np.cos(Dec2) * np.cos(RA1 - RA2))

    # 将结果转换为度
    distance = np.degrees(distance)
    
    return distance
def celestial_coordinate_to_tangential_plane(CatRA, CatDEC, PointRA, PointDEC):
    """
    将天球坐标转化为切平面坐标系
    参数:
    CatRA : array_like
        天球坐标系赤经（单位：度）
    CatDEC : array_like
        天球坐标系赤纬（单位：度）
    PointRA : float
        切平面中心坐标赤经（单位：度）
    PointDEC : float
        切平面中心坐标赤纬（单位：度）

    返回:
    Xi : ndarray
        切平面坐标系的 Xi 坐标
    Eta : ndarray
        切平面坐标系的 Eta 坐标
    """
    
    # 确保输入为 NumPy 数组
    # CatRA = np.asarray(CatRA)
    # CatDEC = np.asarray(CatDEC)

    # 计算 Xi 和 Eta
    Xi = (np.cos(np.radians(CatDEC)) * np.sin(np.radians(CatRA - PointRA))) / (
        np.sin(np.radians(CatDEC)) * np.sin(np.radians(PointDEC)) + 
        np.cos(np.radians(CatDEC)) * np.cos(np.radians(PointDEC)) * 
        np.cos(np.radians(CatRA - PointRA))
    )

    Eta = (np.sin(np.radians(CatDEC)) * np.cos(np.radians(PointDEC)) - 
           np.cos(np.radians(CatDEC)) * np.sin(np.radians(PointDEC)) * 
           np.cos(np.radians(CatRA - PointRA))) / (
        np.sin(np.radians(CatDEC)) * np.sin(np.radians(PointDEC)) + 
        np.cos(np.radians(CatDEC)) * np.cos(np.radians(PointDEC)) * 
        np.cos(np.radians(CatRA - PointRA))
    )
    
    return Xi, Eta
def remove_outliers(data, threshold=3):
    original_size = len(data)
    iteration = 0
    
    while True:
        iteration += 1
        mean = np.mean(data)
        std = np.std(data)
        
        # 定义异常值范围
        lower_bound = mean - threshold * std
        upper_bound = mean + threshold * std
        
        # 筛选出非异常值
        filtered_data = data[(data >= lower_bound) & (data <= upper_bound)]
        
        # 如果没有新的异常值被剔除，则停止迭代
        if len(filtered_data) == len(data):
            break
        
        print(f"Iteration {iteration}: Removed {len(data) - len(filtered_data)} outliers")
        data = filtered_data

    return data
def match(catalog_data,centring_data):
    scale = 0.42
    imagl = 8
    catl = 1200
    errlimt = 1
    #############################################

    # 提取定心数据
    Xi = centring_data['Xcentroid'].values
    Yi = centring_data['Ycentroid'].values
    Hi = centring_data['Flux'].values
    Xi = Xi[:30]
    Yi = Yi[:30]
    Hi = Hi[:30]
    # 提取目录数据
    SID = catalog_data['source_id'].values
    RAc = catalog_data['ra'].values
    DECc = catalog_data['dec'].values
    Magc = catalog_data['phot_g_mean_mag'].values

    # 检查图像上的星星数量
    len_image = len(Xi)
    len_cat = len(SID)

    if len_image > imagl:
        Xi1 = Xi[:imagl]
        Yi1 = Yi[:imagl]
    elif len_image > 2:
        Xi1 = Xi
        Yi1 = Yi
    else:
        raise ValueError('图像上识别的星数量小于3颗！')

    # 选取前 catl 颗星进行匹配
    if len_cat > catl:
        RAc1 = RAc[:catl]
        DECc1 = DECc[:catl]
    else: 
        RAc1 = RAc
        DECc1 = DECc
    # 生成组合
    CatCombT = generate_combinations(catl)
    ImagCombT = generate_combinations(len(Xi1))
    # 计算线段的距离和角度
    ImagX1 = Xi1[ImagCombT[:, 0] ]  # 选择组合中的第一个 X 坐标
    ImagY1 = Yi1[ImagCombT[:, 0] ]  # 选择组合中的第一个 Y 坐标
    ImagX2 = Xi1[ImagCombT[:, 1] ]  # 选择组合中的第二个 X 坐标
    ImagY2 = Yi1[ImagCombT[:, 1] ]  # 选择组合中的第二个 Y 坐标

    # 计算距离
    ImagDis = np.sqrt((ImagX1 - ImagX2) ** 2 + (ImagY1 - ImagY2) ** 2)

    # 计算角度
    ImagAng = np.array(np.degrees(np.arccos((ImagY2 - ImagY1) / ImagDis)))
    ImagAng[ImagX1 > ImagX2] = 360 - ImagAng[ImagX1 > ImagX2]
    ImagDis = ImagDis * scale  # 将 ImagDis 乘以 scale
    CatRA1 = RAc1[CatCombT[:, 0] ]  # 选择组合中的第一个 RA 坐标
    CatDEC1 = DECc1[CatCombT[:, 0] ]  # 选择组合中的第一个 DEC 坐标
    CatRA2 = RAc1[CatCombT[:, 1] ]  # 选择组合中的第二个 RA 坐标
    CatDEC2 = DECc1[CatCombT[:, 1] ]  # 选择组合中的第二个 DEC 坐标
    Xc, Yc = celestial_coordinate_to_tangential_plane(CatRA1, CatDEC1, CatRA2, CatDEC2)

    # 计算距离
    CatDis = angular_distance( CatRA2, CatDEC2,CatRA1,CatDEC1)
    CatDis = CatDis * 3600  # 将 CatDis 乘以 206265
    # 计算角度
    CatAng = np.array(np.degrees(np.arctan2(Xc,Yc)))  # 转换弧度为度
    # CatAng[CatX1 > CatX2] = 360 - CatAng[CatX1 > CatX2]  # 调整角度
        # 确保角度在 0 到 360 度之间
    CatAng[CatAng<0] += 360
    # 定义阈值
    threshold = 1.0 
    # 使用广播计算距离差的绝对值
    distances = np.abs(ImagDis[:, np.newaxis] - CatDis[np.newaxis, :])  # 创建距离矩阵
    # MagDiff= np.abs(ImageMagDiff[:, np.newaxis] - CatMagDiff[np.newaxis, :])
    combinations = np.where((distances < threshold) )  # 找到满足条件的索引
    Ang=[]
    for i, j in zip(*combinations):
        Angtemp = ImagAng[i]-CatAng[j]
        Angtemp =[Angtemp +360 if Angtemp < 0 else Angtemp][0]
        Ang.append(Angtemp)
    Ang = np.array(Ang)
    Ang[Ang < 0] += 360
    Ang = Ang.flatten()
    mAng = find_densest_value(Ang)
    diff_1 = np.abs(Ang - mAng) <= 1
    diff_2 = np.abs(Ang - (mAng + 360)) <= 1
    valid_indices = np.where(diff_1 | diff_2)[0]
    # 提取满足条件的List1和List2的索引号
    i, j = combinations[0][valid_indices], combinations[1][valid_indices]
    CatRA1 = RAc1[CatCombT[j, 0] ]  # 选择组合中的第一个 RA 坐标
    CatDEC1 = DECc1[CatCombT[j, 0] ]  # 选择组合中的第一个 DEC 坐标
    CatRA2 = RAc1[CatCombT[j, 1] ]# 选择组合中的第二个 RA 坐标
    CatDEC2 = DECc1[CatCombT[j, 1] ]  # 选择组合中的第二个 DEC 坐标
    RAcenter = (np.mean(CatRA1)+np.mean(CatRA2))/2
    DECcenter = (np.mean(CatDEC1)+np.mean(CatDEC2))/2
    Cx1,Cy1 = celestial_coordinate_to_tangential_plane(CatRA1, CatDEC1, RAcenter, DECcenter)

    # 示例数组
    array1 = np.hstack((ImagCombT[i, 0],ImagCombT[i, 1]))
    array2 = np.hstack((CatCombT[j, 0],CatCombT[j, 1]))

    # 创建字典来记录对应关系
    correspondences = defaultdict(list)

    # 记录每个值的对应关系
    for i in range(len(array1)):
        correspondences[array1[i]].append(array2[i])
    min_frequency=2
    # 找出最大可能性的对应关系
    max_correspondences = {}
    for key, values in correspondences.items():
        most_common_value, count = Counter(values).most_common(1)[0]
        if count > min_frequency:  # 检查频率是否大于阈值
            max_correspondences[key] = most_common_value
    I=np.array([],dtype='int')
    C=np.array([],dtype='int')
    # 输出最大可能性的对应关系
    for key, value in max_correspondences.items():
        # print(f"Value {key} in array1 corresponds to: {value}")
        I= np.append(I,key)
        C = np.append(C,value)

    Cx1,Cy1 = celestial_coordinate_to_tangential_plane(RAc1[C], DECc1[C],np.mean(RAc1[C]) , np.mean(DECc1[C]))
    # 调用函数
    ddp = PlateModel_4Const(Xi1[I], Yi1[I], Cx1,Cy1)
    Cx, Cy = celestial_coordinate_to_tangential_plane(RAc, DECc, np.mean(RAc1[C]) , np.mean(DECc1[C]))

    #
    Imag2CatX = ddp[0] * Xi - ddp[1] * Yi + ddp[2]
    Imag2CatY = ddp[1] * Xi + ddp[0] * Yi + ddp[3]
    # 运行向量化版本
    lenImage = len(Imag2CatX)
    tempCat = np.zeros(lenImage, dtype=int)
    # 计算每个图像坐标与星图坐标之间的距离，并找到最小值

    for i in range(lenImage):
        distances = np.sqrt((Imag2CatX[i] - Cx) ** 2 + (Imag2CatY[i] - Cy) ** 2)
        tempCat[i] = np.argmin(distances)
    temp_retain=np.arange(lenImage)
    Xc=Cx[tempCat]
    Yc=Cy[tempCat]
    while True:
        # 根据选择的模型计算 dp 和 i2cX, i2cY
        dp = PlateModel_4Const(Xi[temp_retain], Yi[temp_retain], Xc[temp_retain], Yc[temp_retain])
        i2cX = dp[0] * Xi[temp_retain] - dp[1] * Yi[temp_retain] + dp[2]
        i2cY = dp[1] * Xi[temp_retain] + dp[0] * Yi[temp_retain] + dp[3]
        # 计算残差
        Qleast = np.sqrt((i2cX - Xc[temp_retain]) ** 2 + (i2cY - Yc[temp_retain]) ** 2)
        meanQ = np.mean(Qleast)
        stdQ = np.std(Qleast)
        # 删除残差大于2.5倍标准差的星
        temp_del = np.abs(Qleast - meanQ) > 3.5 * stdQ
        if not np.any(temp_del):
            break
        temp_retain = temp_retain[~temp_del]
    Row = scale/206265
    resultStd =stdQ/Row
    print("匹配拟合精度为：",resultStd,"角秒")
    if resultStd>1:
        print("未成功匹配！！！")
    TableMatch = pd.DataFrame({
    'SourceID': SID[tempCat][temp_retain],
    'X': Xi[temp_retain],
    'Y': Yi[temp_retain],
    'RA': RAc[tempCat][temp_retain],
    'DEC': DECc[tempCat][temp_retain],
    'vMag': Magc[tempCat][temp_retain],
    'H': Hi[temp_retain]})
    
    
    # TableDisMatch = pd.DataFrame({
    # 'SourceID': SID[tempCat][temp_del],
    # 'X': Xi[temp_del],
    # 'Y': Yi[temp_del],
    # 'RA': RAc[tempCat][temp_del],
    # 'DEC': DECc[tempCat][temp_del],
    # 'vMag': Magc[tempCat][temp_del],
    # 'H': Hi[temp_del]})
    # print(TableDisMatch)
    
    
    return TableMatch

   