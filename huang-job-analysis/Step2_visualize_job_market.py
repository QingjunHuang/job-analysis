import os

os.environ['MPLBACKEND'] = 'Agg'
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import re
import jieba
import jieba.analyse
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MinMaxScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import f_oneway
import warnings

# import geopandas as gpd
# from shapely.geometry import Point
# world = gpd.read_file('110m_cultural.zip')
# print("数据列名:", world.columns.tolist())  #
# print("前几行:\n", world.head())

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 1. 数据加载与清洗 ====================
print("=" * 60)
print("【1. 数据加载与清洗】")
df = pd.read_csv('cleaned_jobs2.csv')
print(f"原始数据形状: {df.shape}")
print(f"列名: {df.columns.tolist()}")

# 缺失值统计
print("\n缺失值统计:")
print(df.isnull().sum())


# 清洗：处理薪资范围（统一单位k->元）
def parse_salary(s):
    if pd.isna(s):
        return np.nan, np.nan
    s = str(s).lower().replace('k', '').replace('以上', '').replace('以下', '').strip()
    parts = re.findall(r'\d+\.?\d*', s)
    if len(parts) == 1:
        low = high = float(parts[0]) * 1000
    elif len(parts) >= 2:
        low = float(parts[0]) * 1000
        high = float(parts[1]) * 1000
    else:
        low = high = np.nan
    return low, high


df['salary_lower'], df['salary_upper'] = zip(*df['薪资范围'].apply(parse_salary))
df['salary_avg'] = (df['salary_lower'] + df['salary_upper']) / 2


# 清洗经验要求：将字符串转为数值
def parse_exp(exp_str):
    if pd.isna(exp_str):
        return 0, 0
    exp_str = str(exp_str)
    nums = re.findall(r'\d+', exp_str)
    if '在校生/应届生' in exp_str or '1年以下' in exp_str:
        return 0, 1
    elif len(nums) == 1:
        return int(nums[0]), int(nums[0])
    elif len(nums) >= 2:
        return int(nums[0]), int(nums[1])
    else:
        return 0, 0


df['exp_min'], df['exp_max'] = zip(*df['经验要求'].apply(parse_exp))


# 清洗公司规模：统一单位
def parse_size(size_str):
    if pd.isna(size_str):
        return 0, 0
    size_str = str(size_str).replace('人以上', '').replace('人以下', '').strip()
    if '-' in size_str:
        parts = size_str.split('-')
        low = int(parts[0].replace('人', '').strip())
        high = int(parts[1].replace('人', '').strip())
    elif '以上' in size_str:
        low = int(size_str.replace('以上', '').strip())
        high = 1e6
    else:
        low = high = int(size_str)
    return low, high


df['size_min'], df['size_max'] = zip(*df['公司规模'].apply(parse_size))


# 统一公司类型标签
def norm_company_type(ct):
    if pd.isna(ct):
        return '其他'
    ct = str(ct)
    if '上市' in ct:
        return '上市公司'
    elif '外资' in ct or '外企' in ct:
        return '外企'
    elif '国企' in ct:
        return '国企'
    elif '合资' in ct:
        return '合资'
    elif '民营' in ct or '民企' in ct:
        return '民企'
    else:
        return '其他'


df['company_type_norm'] = df['公司性质'].apply(norm_company_type)


# 统一学历标签
def norm_education(edu):
    if pd.isna(edu) or edu == '不限':
        return '不限'
    edu = str(edu)
    if '博士' in edu:
        return '博士'
    elif '硕士' in edu:
        return '硕士'
    elif '本科' in edu:
        return '本科'
    elif '大专' in edu:
        return '大专'
    else:
        return '其他'


df['education_norm'] = df['学历要求'].apply(norm_education)

# 城市名称标准化（简单去除空格）
df['city'] = df['工作地点'].str.strip()

# 删除薪资无效的行
df = df.dropna(subset=['salary_avg'])
print(f"\n清洗后数据形状: {df.shape}")

# ==================== 2. 文本预处理 ====================
print("\n" + "=" * 60)
print("【2. 文本预处理（Jieba + TF-IDF）】")
df['text'] = df['职位名称'].fillna('') + ' ' + df['industry_simple'].fillna('')


def jieba_cut(text):
    return ' '.join(jieba.cut(text))


df['text_cut'] = df['text'].apply(jieba_cut)

tfidf = TfidfVectorizer(max_features=100, stop_words=None)
tfidf_matrix = tfidf.fit_transform(df['text_cut'])
feature_names = tfidf.get_feature_names_out()
print("TF-IDF特征词（前20个）:", feature_names[:20])
tfidf_df = pd.DataFrame(tfidf_matrix.toarray(), columns=feature_names)
df = pd.concat([df, tfidf_df], axis=1)
print(f"技能特征矩阵形状: {tfidf_df.shape}")

# ==================== 3. 岗位聚类与技能画像 ====================
print("\n" + "=" * 60)
print("【3. 岗位聚类与技能画像】")
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df['job_cluster'] = kmeans.fit_predict(tfidf_matrix)

print("各聚类岗位数量:")
cluster_counts = df['job_cluster'].value_counts().sort_index()
for i in range(5):
    print(f"  聚类{i}: {cluster_counts[i]} 个岗位")

print("\n各聚类行业分布:")
cluster_industry = pd.crosstab(df['job_cluster'], df['industry_simple'])
print(cluster_industry)

# 聚类中心关键词
cluster_centers = kmeans.cluster_centers_
top_keywords = []
print("\n各聚类Top10关键词:")
for i in range(5):
    top_idx = cluster_centers[i].argsort()[-10:][::-1]
    top_kw = [feature_names[idx] for idx in top_idx]
    top_keywords.append(top_kw)
    print(f"  聚类{i}: {', '.join(top_kw)}")

# 平均薪资和经验
print("\n各聚类平均薪资（元）:")
print(df.groupby('job_cluster')['salary_avg'].mean().sort_values().to_string())
print("\n各聚类平均最低经验要求（年）:")
print(df.groupby('job_cluster')['exp_min'].mean().sort_values().to_string())

# === 可视化1：PCA降维散点图 ===
pca = PCA(n_components=2, random_state=42)
tfidf_pca = pca.fit_transform(tfidf_matrix.toarray())
plt.figure(figsize=(10, 6))
scatter = plt.scatter(tfidf_pca[:, 0], tfidf_pca[:, 1], c=df['job_cluster'], cmap='viridis', alpha=0.6)
plt.colorbar(scatter, label='聚类标签')
plt.title('岗位聚类PCA降维可视化')
plt.xlabel('第一主成分')
plt.ylabel('第二主成分')
plt.tight_layout()
plt.savefig('cluster_pca.png', dpi=150)
print("已保存聚类散点图: cluster_pca.png")

# === 可视化2：雷达图,每个聚类的技能强度 ===
# 选择各聚类Top5技能绘制雷达图
from math import pi

skills_radar = list(set([kw for sublist in top_keywords for kw in sublist[:5]]))
# 取前8个技能避免雷达图过密
skills_radar = skills_radar[:8]
cluster_skill_mean = df.groupby('job_cluster')[skills_radar].mean().fillna(0)
# 标准化到0-1
scaler_radar = MinMaxScaler()
cluster_skill_scaled = scaler_radar.fit_transform(cluster_skill_mean.T).T
angles = [n / float(len(skills_radar)) * 2 * pi for n in range(len(skills_radar))]
angles += angles[:1]

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
for i in range(5):
    values = cluster_skill_scaled[i].tolist()
    values += values[:1]
    ax.plot(angles, values, linewidth=1, linestyle='solid', label=f'聚类{i}')
    ax.fill(angles, values, alpha=0.1)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(skills_radar, fontsize=10)
ax.legend(loc='upper right', bbox_to_anchor=(1.1, 1.1))
plt.title('各聚类技能强度雷达图')
plt.tight_layout()
plt.savefig('cluster_radar.png', dpi=150)
print("已保存聚类雷达图: cluster_radar.png")

# === 可视化3：聚类-行业热力图 ===
plt.figure(figsize=(10, 6))
sns.heatmap(cluster_industry, annot=True, fmt='d', cmap='Blues')
plt.title('聚类与行业分布热力图')
plt.xlabel('行业')
plt.ylabel('聚类')
plt.tight_layout()
plt.savefig('cluster_industry_heatmap.png', dpi=150)
print("已保存聚类-行业热力图: cluster_industry_heatmap.png")

# ==================== 4. 企业类型对比分析 ====================
print("\n" + "=" * 60)
print("【4. 企业类型对比分析】")


# 企业分组函数（处理NaN）
def classify_company(row):
    if pd.isna(row['size_max']):
        size_max = 0
    else:
        size_max = row['size_max']
    if row['company_type_norm'] == '上市公司' and size_max >= 10000:
        return '大厂'
    elif row['company_type_norm'] == '外企':
        return '外企'
    elif row['company_type_norm'] == '国企':
        return '国企'
    elif row['company_type_norm'] == '合资':
        return '合资'
    elif row['company_type_norm'] == '民企':
        if size_max < 500:
            return '中小厂'
        else:
            return '民企'
    else:
        return '其他'


df['company_group'] = df.apply(classify_company, axis=1)

print("企业类型分布:")
print(df['company_group'].value_counts())

print("\n各企业类型薪资描述性统计:")
group_stats = df.groupby('company_group')['salary_avg'].describe()
print(group_stats.to_string())

# 方差分析（过滤空组）
groups = [df[df['company_group'] == g]['salary_avg'].dropna() for g in df['company_group'].unique() if g != '其他']
groups = [g for g in groups if len(g) > 0]
if len(groups) >= 2:
    f_stat, p_val = f_oneway(*groups)
    print(f"\n方差分析：企业类型间薪资差异 F统计量 = {f_stat:.2f}, p值 = {p_val:.4f}")
else:
    print("\n方差分析：有效组不足，无法计算")

print("\n各企业类型平均技能强度（前5个技能）:")
skill_dims = feature_names[:5]
skill_means = df.groupby('company_group')[skill_dims].mean().fillna(0)
print(skill_means.to_string())

# === 可视化4：企业类型学历分布堆叠柱状图 ===
edu_cross = pd.crosstab(df['company_group'], df['education_norm'], normalize='index')
edu_cross.plot(kind='bar', stacked=True, figsize=(10, 6), colormap='Set2')
plt.title('不同企业类型的学历要求分布')
plt.ylabel('比例')
plt.xlabel('企业类型')
plt.legend(title='学历')
plt.tight_layout()
plt.savefig('company_edu_stacked.png', dpi=150)
print("已保存企业类型学历分布堆叠柱状图: company_edu_stacked.png")

# === 可视化5：企业类型经验要求箱线图 ===
plt.figure(figsize=(10, 6))
sns.boxplot(x='company_group', y='exp_min', data=df, palette='Set3')
plt.title('不同企业类型的最低经验要求分布')
plt.xlabel('企业类型')
plt.ylabel('最低经验要求（年）')
plt.tight_layout()
plt.savefig('company_exp_boxplot.png', dpi=150)
print("已保存企业类型经验箱线图: company_exp_boxplot.png")

# ==================== 5. 薪资异常探测 ====================
print("\n" + "=" * 60)
print("【5. 薪资异常探测（孤立森林 + 箱线图标注）】")
iso_forest = IsolationForest(contamination=0.05, random_state=42)
df['salary_anomaly'] = iso_forest.fit_predict(df[['salary_avg']])
df_anomaly = df[df['salary_anomaly'] == -1]
print(f"检测到异常薪资样本数: {len(df_anomaly)}，占比 {len(df_anomaly) / len(df) * 100:.2f}%")
print("\n异常点薪资统计:")
print(df_anomaly['salary_avg'].describe())
print("\n异常点经验分布:")
print(df_anomaly['exp_min'].value_counts())
print("\n异常点学历分布:")
print(df_anomaly['education_norm'].value_counts())

# === 可视化6：箱线图标注异常点 ===
plt.figure(figsize=(10, 6))
# 绘制箱线图
box = plt.boxplot(df['salary_avg'], patch_artist=True, showfliers=False)
# 添加异常点（不同颜色）
anomaly_salaries = df_anomaly['salary_avg']
plt.scatter(np.ones_like(anomaly_salaries), anomaly_salaries, color='red', label='异常点', alpha=0.6)
plt.xticks([1], ['薪资'])
plt.ylabel('月薪（元）')
plt.title('薪资分布箱线图（红色点为孤立森林异常点）')
plt.legend()
plt.tight_layout()
plt.savefig('salary_anomaly_boxplot.png', dpi=150)
print("已保存薪资异常箱线图: salary_anomaly_boxplot.png")

# ==================== 6. 城市与岗位交叉分析 ====================
print("\n" + "=" * 60)
print("【6. 城市与岗位交叉分析】")

# 城市岗位数量
city_counts = df['city'].value_counts()
print("各城市岗位数量:")
print(city_counts.to_string())

# 城市平均薪资
city_salary = df.groupby('city')['salary_avg'].mean().sort_values(ascending=False)
print("\n各城市平均薪资（降序）:")
print(city_salary.to_string())

# 城市×聚类平均薪资透视表
pivot_salary = df.pivot_table(values='salary_avg', index='city', columns='job_cluster', aggfunc='mean')
print("\n各城市各聚类平均薪资（热力图数据）:")
print(pivot_salary.to_string())

# 技能需求强度（以第一个技能为例）
skill_of_interest = feature_names[0]
skill_city = df.groupby('city')[skill_of_interest].mean().sort_values(ascending=False)
print(f"\n各城市技能 '{skill_of_interest}' 需求强度:")
print(skill_city.to_string())

# === 可视化7：城市薪资热力图（城市×聚类） ===
plt.figure(figsize=(12, 8))
sns.heatmap(pivot_salary, annot=True, fmt='.0f', cmap='YlOrRd')
plt.title('各城市不同岗位聚类平均薪资热力图')
plt.xlabel('岗位聚类')
plt.ylabel('城市')
plt.tight_layout()
plt.savefig('city_cluster_heatmap.png', dpi=150)
print("已保存城市-聚类薪资热力图: city_cluster_heatmap.png")

# === 可视化8：分组箱线图（按城市） ===
# 选择岗位数量较多的前10个城市，避免图太拥挤
top_cities = city_counts.head(10).index.tolist()
df_top_cities = df[df['city'].isin(top_cities)]
plt.figure(figsize=(14, 6))
sns.boxplot(x='city', y='salary_avg', data=df_top_cities, palette='Set3')
plt.title('主要城市薪资分布箱线图')
plt.xlabel('城市')
plt.ylabel('月薪（元）')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('city_salary_boxplot.png', dpi=150)
print("已保存城市薪资箱线图: city_salary_boxplot.png")

# === 可视化9：GeoPandas城市薪资分布地图 ===
try:
    import geopandas as gpd
    from shapely.geometry import Point

    # 构建部分城市坐标,这里是不分重点城市，重点只看分布情况
    city_coords = {
        '北京': (116.40, 39.90),
        '上海': (121.47, 31.23),
        '广州': (113.27, 23.13),
        '深圳': (114.07, 22.62),
        '杭州': (120.15, 30.28),
        '成都': (104.07, 30.67),
        '武汉': (114.31, 30.52),
        '西安': (108.94, 34.34),
        '南京': (118.78, 32.04),
        '重庆': (106.55, 29.56),
        '天津': (117.20, 39.13),
        '苏州': (120.58, 31.30),
        '郑州': (113.65, 34.76),
        '长沙': (112.94, 28.23),
        '青岛': (120.38, 36.07),
        '沈阳': (123.43, 41.80),
        '宁波': (121.62, 29.86),
        '济南': (117.00, 36.65),
        '哈尔滨': (126.63, 45.75),
        '长春': (125.32, 43.82),
        '福州': (119.30, 26.08),
        '南宁': (108.32, 22.84),
        '昆明': (102.73, 25.04),
        '贵阳': (106.71, 26.57),
        '太原': (112.56, 37.87),
        '石家庄': (114.51, 38.04),
        '南昌': (115.89, 28.68),
        '合肥': (117.27, 31.86),
        '兰州': (103.83, 36.06),
        '西宁': (101.78, 36.62),
        '银川': (106.28, 38.47),
        '乌鲁木齐': (87.68, 43.77),
        '呼和浩特': (111.65, 40.82),
        '拉萨': (91.11, 29.97),
        '海口': (110.35, 20.02),
        '厦门': (118.10, 24.46),
    }

    # 计算每个城市的平均薪资
    city_avg_salary = df.groupby('city')['salary_avg'].mean().reset_index()
    city_avg_salary.columns = ['city', 'avg_salary']

    # 添加坐标
    city_avg_salary['lon'] = city_avg_salary['city'].map(lambda x: city_coords.get(x, (np.nan, np.nan))[0])
    city_avg_salary['lat'] = city_avg_salary['city'].map(lambda x: city_coords.get(x, (np.nan, np.nan))[1])
    city_avg_salary = city_avg_salary.dropna(subset=['lon', 'lat'])

    # 创建GeoDataFrame
    geometry = [Point(xy) for xy in zip(city_avg_salary['lon'], city_avg_salary['lat'])]
    gdf = gpd.GeoDataFrame(city_avg_salary, geometry=geometry, crs='EPSG:4326')

    # 获取中国地图（使用自然地球数据）
    # world = gpd.read_file(gpd.datasets.get_path('naturalearth_lowres'))
    world = gpd.read_file('110m_cultural.zip')
    # china = world[world['name'] == 'China']
    china = world[world['ADMIN'] == 'China']

    # 绘图
    fig, ax = plt.subplots(figsize=(12, 8))
    china.plot(ax=ax, color='lightgray', edgecolor='black')
    gdf.plot(ax=ax, column='avg_salary', cmap='RdYlGn', legend=True,
             markersize=50, legend_kwds={'label': '平均薪资（元）', 'orientation': 'horizontal'})
    ax.set_title('中国主要城市IT岗位平均薪资分布')
    ax.set_xlim(70, 140)
    ax.set_ylim(0, 60)
    plt.tight_layout()
    plt.savefig('city_salary_map.png', dpi=150)
    print("已保存GeoPandas城市薪资地图: city_salary_map.png")
except Exception as e:
    print(f"GeoPandas绘图失败（可能缺少库或数据），错误: {e}")

# ==================== 7. 预测模型构建（修正数据泄露） ====================
print("\n" + "=" * 60)
print("【7. 预测模型构建（多元线性回归）】")

# 准备特征
categorical_features = ['company_group', 'city', 'education_norm']
numeric_features = ['exp_min', 'exp_max', 'size_min', 'size_max']
# 文本特征（TF-IDF）已经存在，但为了避免泄露，我们只使用训练集上的TF-IDF
# 这里重新划分数据，并在训练集上重新计算TF-IDF和聚类
df_model = df.dropna(subset=['salary_avg', 'exp_min', 'exp_max', 'size_min', 'size_max', 'education_norm']).copy()
print(f"建模样本数: {len(df_model)}")

# 划分训练集和测试集
X_other = df_model[categorical_features + numeric_features]
y = df_model['salary_avg']
X_train_other, X_test_other, y_train, y_test, train_idx, test_idx = train_test_split(
    X_other, y, df_model.index, test_size=0.3, random_state=42)

# 在训练集上重新进行文本预处理和TF-IDF（仅使用训练集的文本）
train_text = df_model.loc[train_idx, 'text_cut']
test_text = df_model.loc[test_idx, 'text_cut']

tfidf2 = TfidfVectorizer(max_features=50, stop_words=None)  # 减少特征数避免过拟合
tfidf_train = tfidf2.fit_transform(train_text)
tfidf_test = tfidf2.transform(test_text)
feature_names2 = tfidf2.get_feature_names_out()

# 将TF-IDF特征加入训练/测试特征矩阵
X_train_tfidf = pd.DataFrame(tfidf_train.toarray(), columns=feature_names2, index=train_idx)
X_test_tfidf = pd.DataFrame(tfidf_test.toarray(), columns=feature_names2, index=test_idx)

# 合并其他特征
X_train = pd.concat([X_train_other, X_train_tfidf], axis=1)
X_test = pd.concat([X_test_other, X_test_tfidf], axis=1)

print(f"训练集样本数: {len(X_train)}, 测试集样本数: {len(X_test)}")
print(f"特征总数: {X_train.shape[1]}")

# 预处理：数值特征标准化，类别特征独热编码
numeric_features_final = [col for col in numeric_features if col in X_train.columns]
categorical_features_final = [col for col in categorical_features if col in X_train.columns]
text_features_final = [col for col in feature_names2 if col in X_train.columns]

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features_final),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features_final)
    ],
    remainder='passthrough'  # 保留文本特征（不缩放）
)

# 线性回归
lr_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', LinearRegression())])
lr_pipeline.fit(X_train, y_train)
y_pred = lr_pipeline.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print("\n【线性回归】")
print(f"RMSE: {rmse:.2f} 元")
print(f"R²: {r2:.4f}")

# Ridge回归
ridge = Ridge(alpha=1.0)
ridge_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', ridge)])
ridge_pipeline.fit(X_train, y_train)
y_pred_ridge = ridge_pipeline.predict(X_test)
rmse_ridge = np.sqrt(mean_squared_error(y_test, y_pred_ridge))
r2_ridge = r2_score(y_test, y_pred_ridge)
print("\n【Ridge回归】")
print(f"RMSE: {rmse_ridge:.2f} 元")
print(f"R²: {r2_ridge:.4f}")

# Lasso回归
lasso = Lasso(alpha=0.001, max_iter=10000)
lasso_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', lasso)])
lasso_pipeline.fit(X_train, y_train)
y_pred_lasso = lasso_pipeline.predict(X_test)
rmse_lasso = np.sqrt(mean_squared_error(y_test, y_pred_lasso))
r2_lasso = r2_score(y_test, y_pred_lasso)
print("\n【Lasso回归】")
print(f"RMSE: {rmse_lasso:.2f} 元")
print(f"R²: {r2_lasso:.4f}")

# Ridge调参
param_grid = {'regressor__alpha': [0.1, 1, 10, 100]}
grid = GridSearchCV(ridge_pipeline, param_grid, cv=5, scoring='r2')
grid.fit(X_train, y_train)
print("\n【Ridge调参】")
print(f"最优alpha: {grid.best_params_['regressor__alpha']}")
print(f"最优交叉验证R²: {grid.best_score_:.4f}")

best_model = grid.best_estimator_
y_pred_best = best_model.predict(X_test)
rmse_best = np.sqrt(mean_squared_error(y_test, y_pred_best))
r2_best = r2_score(y_test, y_pred_best)
print(f"测试集R²: {r2_best:.4f}")
print(f"测试集RMSE: {rmse_best:.2f} 元")

# 特征重要性（回归系数）
preprocessor.fit(X_train)
feature_names_transformed = preprocessor.get_feature_names_out()
coef = best_model.named_steps['regressor'].coef_

# 确保长度一致
min_len = min(len(feature_names_transformed), len(coef))
feature_names_transformed = feature_names_transformed[:min_len]
coef = coef[:min_len]

coef_df = pd.DataFrame({'feature': feature_names_transformed, 'coef': coef})
coef_df = coef_df.sort_values(by='coef', ascending=False)
print("\n【特征重要性Top20】")
print(coef_df.head(20).to_string())

# === 可视化10：特征重要性条形图 ===
plt.figure(figsize=(10, 8))
top20 = coef_df.head(20)
plt.barh(top20['feature'], top20['coef'], color='steelblue')
plt.xlabel('回归系数')
plt.title('薪资预测模型特征重要性Top20')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)
print("已保存特征重要性条形图: feature_importance.png")

# 保存模型
import joblib

joblib.dump(best_model, 'salary_predictor.pkl')
print("模型已保存为 salary_predictor.pkl")

print("\n" + "=" * 60)
print(
    "【所有分析完成】共计生成图表: cluster_pca.png, cluster_radar.png, cluster_industry_heatmap.png, company_edu_stacked.png, company_exp_boxplot.png, salary_anomaly_boxplot.png, city_cluster_heatmap.png, city_salary_boxplot.png, city_salary_map.png, feature_importance.png")