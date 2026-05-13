# https://www.heywhale.com/ 和鲸社区 (Heywhale)
# 拉勾网计算机岗位招聘数据

import pandas as pd
import numpy as np
import re

# -------------------- 数据读取 --------------------
df = pd.read_csv('job_data_20260309.csv')  # 请替换为实际文件路径，如遇编码问题可添加 encoding='gbk'
print("原始数据形状:", df.shape)

# -------------------- 基础清洗 --------------------
# 删除完全重复行
df.drop_duplicates(inplace=True)

# 提取城市（已做，此处确保city列存在）
def extract_city(location):
    if pd.isna(location):
        return np.nan
    return str(location).split('-')[0].strip()

df['city'] = df['工作地点'].apply(extract_city)

# -------------------- 薪资解析（修正版） --------------------
def parse_salary(salary_str):
    """
    将薪资范围字符串解析为下限、上限、平均月薪（元/月）
    支持格式：
        - "8.5千-1.2万"
        - "7千-1.4万·13薪"
        - "2-3万·13薪"
        - "5千-1万"
        - "6.3-9.7千"
        - "3千及以下"
        - 空值或无法解析返回 (np.nan, np.nan, np.nan)
    """
    if pd.isna(salary_str) or salary_str == '':
        return np.nan, np.nan, np.nan

    # 去除 "·13薪" 等后缀
    s = re.sub(r'[·\u2022]13薪.*$', '', str(salary_str)).strip()

    # 处理 "3千及以下" 类特殊文本
    if '及以下' in s or '以下' in s:
        num = re.findall(r'(\d+(?:\.\d+)?)', s)
        if num:
            val = float(num[0])
            unit = '千' if '千' in s else '万' if '万' in s else ''
            multiplier = 1000 if unit == '千' else 10000 if unit == '万' else 1
            lower = val * multiplier
            upper = lower  # 将上限设为与下限相同
            avg = lower
            return lower, upper, avg
        else:
            return np.nan, np.nan, np.nan

    parts = s.split('-')
    if len(parts) != 2:
        return np.nan, np.nan, np.nan

    left, right = parts[0].strip(), parts[1].strip()

    # 判断整体字符串中是否包含“万”或“千”，作为默认单位
    whole_unit = None
    if '万' in s:
        whole_unit = '万'
    elif '千' in s:
        whole_unit = '千'

    def get_value(part, default_unit):
        num = re.findall(r'(\d+(?:\.\d+)?)', part)
        if not num:
            return np.nan
        val = float(num[0])
        # 判断part中是否有单位
        if '万' in part:
            multiplier = 10000
        elif '千' in part:
            multiplier = 1000
        else:
            # 使用默认单位
            if default_unit == '万':
                multiplier = 10000
            elif default_unit == '千':
                multiplier = 1000
            else:
                # 极少数情况（如纯数字区间），假设单位为“千”
                multiplier = 1000
        return val * multiplier

    lower = get_value(left, whole_unit)
    upper = get_value(right, whole_unit)

    if np.isnan(lower) or np.isnan(upper):
        return np.nan, np.nan, np.nan

    avg = (lower + upper) / 2
    return lower, upper, avg

# 应用薪资解析
df[['salary_lower', 'salary_upper', 'salary_avg']] = df['薪资范围'].apply(
    lambda x: pd.Series(parse_salary(x))
)

# -------------------- 公司性质规范化 --------------------
def normalize_company_type(comp_type):
    if pd.isna(comp_type):
        return np.nan
    t = str(comp_type).strip()
    if '国企' in t or '国有' in t:
        return '国企'
    if '外资' in t or '外企' in t or '外商' in t or '欧美' in t or '非欧美' in t:
        return '外企'
    if '合资' in t or '合营' in t:
        return '合资'
    if '上市' in t:
        return '上市公司'
    if '民营' in t or '私营' in t or '民企' in t:
        return '民企'
    if '事业单位' in t or '事业' in t:
        return '事业单位'
    return '其他'

df['company_type_norm'] = df['公司性质'].apply(normalize_company_type)

# -------------------- 公司规模解析 --------------------
def parse_company_size(size_str):
    """
    将规模字符串转换为最小人数和最大人数
    例如："少于50人" -> (0, 50)
         "50-150人" -> (50, 150)
         "1000-5000人" -> (1000, 5000)
         "10000人以上" -> (10000, np.nan)
    """
    if pd.isna(size_str):
        return np.nan, np.nan
    s = str(size_str).replace('人', '').strip()
    if '少于' in s:
        num = re.findall(r'\d+', s)
        if num:
            return 0, float(num[0])
    elif '以上' in s:
        num = re.findall(r'\d+', s)
        if num:
            return float(num[0]), np.nan
    elif '-' in s:
        parts = s.split('-')
        if len(parts) == 2:
            try:
                lower = float(parts[0].strip())
                upper = float(parts[1].strip())
                return lower, upper
            except:
                pass
    # 其他格式（如直接数字）
    num = re.findall(r'\d+', s)
    if num:
        v = float(num[0])
        return v, v
    return np.nan, np.nan

df[['size_min', 'size_max']] = df['公司规模'].apply(
    lambda x: pd.Series(parse_company_size(x))
)

# -------------------- 经验要求解析 --------------------
def parse_experience(exp_str):
    """
    解析经验要求，返回最小经验（年）和最大经验（年）
    例如："在校生/应届生" -> (0, 0)
         "无需经验" -> (0, 0)
         "1年及以上" -> (1, np.nan)
         "1-3年" -> (1, 3)
         "1年" -> (1, 1)
    """
    if pd.isna(exp_str):
        return np.nan, np.nan
    s = str(exp_str).strip()
    if '应届生' in s or '在校生' in s or '无需经验' in s:
        return 0, 0
    # 匹配 "X年及以上" 或 "X年以上"
    m = re.search(r'(\d+(?:\.\d+)?)年\s*及以上?', s)
    if m:
        v = float(m.group(1))
        return v, np.nan
    # 匹配 "X-Y年"
    m = re.search(r'(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)年', s)
    if m:
        return float(m.group(1)), float(m.group(2))
    # 匹配 "X年" 单个数字
    m = re.search(r'(\d+(?:\.\d+)?)年', s)
    if m:
        v = float(m.group(1))
        return v, v
    return np.nan, np.nan

df[['exp_min', 'exp_max']] = df['经验要求'].apply(
    lambda x: pd.Series(parse_experience(x))
)

# -------------------- 学历要求标准化 --------------------
def normalize_education(edu_str):
    if pd.isna(edu_str):
        return np.nan
    edu = str(edu_str).strip()
    if '博士' in edu:
        return '博士'
    if '硕士' in edu or '研究生' in edu:
        return '硕士'
    if '本科' in edu:
        return '本科'
    if '大专' in edu:
        return '大专'
    if '中技' in edu or '中专' in edu:
        return '中专/中技'
    if '高中' in edu:
        return '高中'
    if '初中' in edu:
        return '初中及以下'
    # 异常值（如“客户服务”）设为缺失
    return np.nan

df['education_norm'] = df['学历要求'].apply(normalize_education)

# -------------------- 可选：清理所属行业中的括号内容（简化） --------------------
def simplify_industry(ind):
    if pd.isna(ind):
        return np.nan
    # 去除括号及内容
    return re.sub(r'[（(].*?[）)]', '', str(ind)).strip()

df['industry_simple'] = df['所属行业'].apply(simplify_industry)


# 可根据需要删除其他原始文本列（可选）
# df.drop(columns=['薪资范围', '公司性质', '公司规模', '经验要求', '学历要求', '所属行业'], inplace=True)

# -------------------- 保存清洗后数据 --------------------
df.to_csv('cleaned_jobs2.csv', index=False, encoding='utf-8-sig')
print("清洗完成，已保存至 cleaned_jobs2.csv")
print("清洗后数据形状:", df.shape)
print("前几行:\n", df.head())