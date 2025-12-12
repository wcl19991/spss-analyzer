import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency
import pyreadstat
import warnings
import tempfile
import os

warnings.filterwarnings('ignore')

# 设置matplotlib中文字体（如果需要）
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 设置页面配置（必须是第一个Streamlit命令）
st.set_page_config(
    page_title="通用SPSS数据分析仪表板",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 应用标题
st.title("📊 通用SPSS数据综合分析仪表板")
st.markdown("---")


def main():
    """主应用函数"""
    # 文件上传
    uploaded_file = st.sidebar.file_uploader("上传SPSS数据文件 (.sav)", type=['sav'])

    # 初始化变量
    df = None
    meta = None
    variable_info = {}
    value_labels = {}

    def load_data(uploaded_file):
        """加载SPSS数据文件并提取元数据"""
        try:
            # 创建临时文件
            with tempfile.NamedTemporaryFile(delete=False, suffix='.sav') as tmp_file:
                # 将上传的文件内容写入临时文件
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name

            # 使用pyreadstat读取临时文件
            df, meta = pyreadstat.read_sav(tmp_path)

            # 删除临时文件
            os.unlink(tmp_path)

            return df, meta
        except Exception as e:
            # 确保临时文件被删除
            if 'tmp_path' in locals() and os.path.exists(tmp_path):
                os.unlink(tmp_path)
            st.error(f"数据加载错误: {e}")
            return None, None

    def extract_metadata(meta):
        """从元数据中提取变量信息和值标签"""
        variable_info = {}
        value_labels = {}

        if hasattr(meta, 'column_names') and hasattr(meta, 'column_labels'):
            # 提取变量信息
            for i, col_name in enumerate(meta.column_names):
                # 使用变量标签，如果没有标签则使用变量名
                if i < len(meta.column_labels) and meta.column_labels[i]:
                    variable_info[col_name] = meta.column_labels[i]
                else:
                    variable_info[col_name] = col_name

        if hasattr(meta, 'variable_value_labels'):
            # 提取值标签
            value_labels = meta.variable_value_labels.copy()

        return variable_info, value_labels

    def create_crosstab(df, row_var, col_var, normalize=False, row_merge_dict=None, col_merge_dict=None,
                        apply_labels=False, value_labels=None):
        """创建交叉表，支持行列合并和应用值标签"""
        try:
            # 检查变量是否存在
            if row_var not in df.columns or col_var not in df.columns:
                return None

            # 创建数据副本
            temp_df = df[[row_var, col_var]].copy()

            # 应用行合并
            if row_merge_dict:
                temp_df[row_var] = temp_df[row_var].apply(lambda x: row_merge_dict.get(x, x))

            # 应用列合并
            if col_merge_dict:
                temp_df[col_var] = temp_df[col_var].apply(lambda x: col_merge_dict.get(x, x))

            # 应用值标签（在合并之后应用）
            if apply_labels and value_labels:
                # 应用行变量的值标签
                if row_var in value_labels:
                    temp_df[row_var] = temp_df[row_var].apply(lambda x: value_labels[row_var].get(x, x))

                # 应用列变量的值标签
                if col_var in value_labels:
                    temp_df[col_var] = temp_df[col_var].apply(lambda x: value_labels[col_var].get(x, x))

            # 处理缺失值
            temp_df = temp_df.dropna()

            if len(temp_df) == 0:
                return None

            if normalize:
                crosstab = pd.crosstab(temp_df[row_var], temp_df[col_var],
                                       normalize='columns' if normalize == 'columns' else
                                       'index' if normalize == 'index' else
                                       'all')
                crosstab = crosstab.round(4) * 100  # 转换为百分比
            else:
                crosstab = pd.crosstab(temp_df[row_var], temp_df[col_var])

            return crosstab
        except Exception as e:
            st.error(f"创建交叉表时出错: {e}")
            return None

    def apply_value_labels_to_series(series, labels_dict):
        """应用值标签到Series"""
        if series.name in labels_dict:
            # 创建映射字典，确保键的类型匹配
            mapping_dict = {}
            for k, v in labels_dict[series.name].items():
                # 尝试将键转换为与series相同的数据类型
                try:
                    if pd.api.types.is_numeric_dtype(series):
                        mapping_dict[float(k)] = v
                    else:
                        mapping_dict[k] = v
                except:
                    mapping_dict[k] = v

            return series.map(mapping_dict).fillna(series)
        return series

    def perform_chi2_test(df, var1, var2, var1_merge_dict=None, var2_merge_dict=None):
        """执行卡方检验，支持变量合并"""
        try:
            # 创建数据副本
            temp_df = df[[var1, var2]].copy()

            # 应用变量合并
            if var1_merge_dict:
                temp_df[var1] = temp_df[var1].apply(lambda x: var1_merge_dict.get(x, x))

            if var2_merge_dict:
                temp_df[var2] = temp_df[var2].apply(lambda x: var2_merge_dict.get(x, x))

            temp_df = temp_df.dropna()
            if len(temp_df) == 0:
                return None, None, None

            contingency_table = pd.crosstab(temp_df[var1], temp_df[var2])
            if contingency_table.size == 0:
                return None, None, None

            chi2, p_value, dof, expected = chi2_contingency(contingency_table)
            return chi2, p_value, dof
        except Exception as e:
            st.warning(f"无法执行卡方检验: {e}")
            return None, None, None

    def analyze_single_variable(df, var, value_labels, variable_info, merge_dict=None, apply_labels=False):
        """单变量统计分析，支持类别合并和应用值标签"""
        try:
            if var not in df.columns:
                return None, None

            # 创建数据副本
            data = df[var].copy()

            # 应用合并
            if merge_dict:
                data = data.apply(lambda x: merge_dict.get(x, x))

            # 应用值标签（在合并之后应用）
            if apply_labels and var in value_labels:
                data = data.apply(lambda x: value_labels[var].get(x, x))

            # 处理缺失值
            data = data.dropna()

            if len(data) == 0:
                return None, None

            # 统计信息
            stats = {}
            stats['样本数'] = len(data)
            stats['缺失值数'] = df[var].isnull().sum()
            stats['缺失率%'] = (stats['缺失值数'] / len(df) * 100).round(2)
            stats['唯一值数'] = data.nunique()
            stats['原始唯一值数'] = df[var].dropna().nunique()

            # 判断变量类型
            is_numeric = pd.api.types.is_numeric_dtype(df[var])  # 使用原始数据判断类型

            if is_numeric and data.apply(lambda x: isinstance(x, (int, float, np.number))).all():
                # 数值变量统计（确保数据是数值型）
                try:
                    numeric_data = pd.to_numeric(data, errors='coerce').dropna()
                    if len(numeric_data) > 0:
                        stats['均值'] = numeric_data.mean()
                        stats['中位数'] = numeric_data.median()
                        stats['标准差'] = numeric_data.std()
                        stats['最小值'] = numeric_data.min()
                        stats['最大值'] = numeric_data.max()
                        stats['四分位数(Q1)'] = numeric_data.quantile(0.25)
                        stats['四分位数(Q3)'] = numeric_data.quantile(0.75)
                        stats['偏度'] = numeric_data.skew()
                        stats['峰度'] = numeric_data.kurtosis()
                except:
                    # 如果无法转换为数值，当作分类变量处理
                    is_numeric = False

            if not is_numeric or (stats['唯一值数'] <= 20 and stats['唯一值数'] > 0):
                # 分类变量统计或离散数值当作分类处理
                freq_table = data.value_counts()
                freq_table = freq_table.reset_index()
                freq_table.columns = ['类别', '频数']
                freq_table['百分比%'] = (freq_table['频数'] / len(data) * 100).round(2)
                freq_table = freq_table.sort_values('频数', ascending=False)
            else:
                # 连续数值变量，创建分组频数表
                try:
                    numeric_data = pd.to_numeric(data, errors='coerce').dropna()
                    if len(numeric_data) > 0:
                        # 自动确定分组数量
                        n_bins = min(10, max(5, int(len(numeric_data) ** 0.5)))
                        hist, bin_edges = np.histogram(numeric_data, bins=n_bins)

                        freq_table = pd.DataFrame({
                            '区间': [f"{bin_edges[i]:.1f}-{bin_edges[i + 1]:.1f}" for i in range(len(hist))],
                            '频数': hist,
                            '百分比%': (hist / len(numeric_data) * 100).round(2)
                        })
                    else:
                        freq_table = None
                except:
                    freq_table = None

            return stats, freq_table

        except Exception as e:
            st.error(f"单变量分析出错: {e}")
            return None, None

    def calculate_nps(df, nps_var, value_labels, merge_dict=None, conditions=None):
        """计算NPS值，支持合并多个变量和条件筛选"""
        try:
            # 首先应用条件筛选
            if conditions:
                filtered_df = df.copy()
                for condition in conditions:
                    cond_var, cond_values, cond_operator = condition
                    if cond_var not in filtered_df.columns:
                        return None, None

                    # 确保cond_values是列表
                    if not isinstance(cond_values, list):
                        cond_values = [cond_values]

                    # 根据操作符筛选数据
                    if cond_operator == "等于":
                        # 使用isin处理多值条件
                        filtered_df = filtered_df[filtered_df[cond_var].isin(cond_values)]
                    elif cond_operator == "不等于":
                        # 使用~isin处理多值条件
                        filtered_df = filtered_df[~filtered_df[cond_var].isin(cond_values)]
                    elif cond_operator == "大于":
                        # 对于数值比较，使用第一个值
                        if cond_values:
                            try:
                                val = float(cond_values[0])
                                filtered_df = filtered_df[filtered_df[cond_var] > val]
                            except:
                                st.warning(f"条件值 '{cond_values[0]}' 无法转换为数值，跳过此条件")
                    elif cond_operator == "小于":
                        if cond_values:
                            try:
                                val = float(cond_values[0])
                                filtered_df = filtered_df[filtered_df[cond_var] < val]
                            except:
                                st.warning(f"条件值 '{cond_values[0]}' 无法转换为数值，跳过此条件")
                    elif cond_operator == "大于等于":
                        if cond_values:
                            try:
                                val = float(cond_values[0])
                                filtered_df = filtered_df[filtered_df[cond_var] >= val]
                            except:
                                st.warning(f"条件值 '{cond_values[0]}' 无法转换为数值，跳过此条件")
                    elif cond_operator == "小于等于":
                        if cond_values:
                            try:
                                val = float(cond_values[0])
                                filtered_df = filtered_df[filtered_df[cond_var] <= val]
                            except:
                                st.warning(f"条件值 '{cond_values[0]}' 无法转换为数值，跳过此条件")
                    elif cond_operator == "包含":
                        # 文本包含，只取第一个值
                        if cond_values:
                            filtered_df = filtered_df[
                                filtered_df[cond_var].astype(str).str.contains(str(cond_values[0]), na=False)]
                    elif cond_operator == "不包含":
                        if cond_values:
                            filtered_df = filtered_df[
                                ~filtered_df[cond_var].astype(str).str.contains(str(cond_values[0]), na=False)]

                if len(filtered_df) == 0:
                    return None, None
            else:
                filtered_df = df

            # 检查是否是单变量或多变量
            if isinstance(nps_var, str):
                # 单变量NPS
                if nps_var not in filtered_df.columns:
                    return None, None

                nps_data = filtered_df[nps_var].dropna()
            else:
                # 多变量合并NPS
                # 检查变量是否存在
                valid_vars = [v for v in nps_var if v in filtered_df.columns]
                if not valid_vars:
                    return None, None

                # 计算每个受访者的平均NPS分数
                nps_data = filtered_df[valid_vars].mean(axis=1, skipna=True)
                nps_data = nps_data.dropna()

            if len(nps_data) == 0:
                return None, None

            # 确保数据是数值型
            nps_data = pd.to_numeric(nps_data, errors='coerce').dropna()

            if len(nps_data) == 0:
                return None, None

            # 应用合并规则（如果有）
            if merge_dict:
                nps_data = nps_data.apply(lambda x: merge_dict.get(x, x))
                # 重新转换为数值型
                nps_data = pd.to_numeric(nps_data, errors='coerce').dropna()

            if len(nps_data) == 0:
                return None, None

            # NPS分类
            promoters = nps_data[nps_data >= 9].count()  # 推荐者 (9-10分)
            passives = nps_data[(nps_data >= 7) & (nps_data <= 8)].count()  # 被动者 (7-8分)
            detractors = nps_data[nps_data <= 6].count()  # 贬损者 (0-6分)
            total = promoters + passives + detractors

            if total == 0:
                return None, None

            # 计算NPS
            nps_score = ((promoters - detractors) / total) * 100

            # 详细统计
            nps_stats = {
                '总样本数': total,
                '推荐者数 (9-10分)': promoters,
                '被动者数 (7-8分)': passives,
                '贬损者数 (0-6分)': detractors,
                '推荐者比例%': (promoters / total * 100).round(2),
                '被动者比例%': (passives / total * 100).round(2),
                '贬损者比例%': (detractors / total * 100).round(2),
                'NPS得分': round(nps_score, 2)
            }

            # 分数分布
            score_dist = nps_data.value_counts().sort_index()
            score_dist_df = score_dist.reset_index()
            score_dist_df.columns = ['分数', '频数']
            score_dist_df['百分比%'] = (score_dist_df['频数'] / total * 100).round(2)

            return nps_stats, score_dist_df

        except Exception as e:
            st.error(f"NPS计算出错: {e}")
            return None, None

    def create_merge_interface(var_name, unique_values, value_labels=None, df=None):
        """创建合并类别界面"""
        if df is None:
            return {}

        st.markdown(f"### 📝 {var_name} 类别合并设置")

        # 显示原始类别和频数
        unique_counts = df[var_name].value_counts().to_dict()

        merge_data = []
        for value in unique_values:
            if pd.isna(value):
                continue
            label = value_labels.get(value, str(value)) if value_labels else str(value)
            count = unique_counts.get(value, 0)
            merge_data.append({
                '原始值': value,
                '原始标签': label,
                '频数': count,
                '合并到': ''
            })

        merge_df = pd.DataFrame(merge_data)

        # 显示原始类别
        st.markdown("**原始类别分布:**")
        st.dataframe(merge_df[['原始值', '原始标签', '频数']])

        # 合并设置
        st.markdown("**设置合并规则:**")

        # 方法1: 手动输入合并规则
        st.markdown("**方法1: 手动输入合并规则**")
        st.markdown("格式示例: `{1: '低分组', 2: '低分组', 3: '中分组', 4: '高分组', 5: '高分组'}`")

        merge_rule_str = st.text_area(
            "输入合并规则 (字典格式):",
            value="{}",
            height=100,
            key=f"merge_rule_{var_name}"
        )

        # 方法2: 交互式合并
        st.markdown("**方法2: 交互式合并**")

        # 获取所有不重复的原始值
        original_values = [v for v in unique_values if not pd.isna(v)]

        # 创建合并组
        merge_groups = {}

        # 允许用户定义分组
        num_groups = st.number_input("设置分组数量:", min_value=1, max_value=10, value=2, key=f"num_groups_{var_name}")

        for i in range(num_groups):
            group_name = st.text_input(f"分组 {i + 1} 名称:", value=f"分组{i + 1}", key=f"group_name_{var_name}_{i}")
            selected_values = st.multiselect(
                f"选择分配到 '{group_name}' 的原始值:",
                options=original_values,
                format_func=lambda x: f"{x}: {value_labels.get(x, str(x)) if value_labels else str(x)}",
                key=f"group_values_{var_name}_{i}"
            )

            for value in selected_values:
                merge_groups[value] = group_name

        # 合并两种方法的规则
        try:
            manual_rule = eval(merge_rule_str) if merge_rule_str.strip() else {}
            if not isinstance(manual_rule, dict):
                manual_rule = {}
        except:
            manual_rule = {}

        # 合并手动规则和交互式规则
        final_merge_dict = {}
        final_merge_dict.update(manual_rule)
        final_merge_dict.update(merge_groups)

        # 显示合并结果预览
        if final_merge_dict:
            st.markdown("**合并结果预览:**")
            preview_df = pd.DataFrame([
                {
                    '原始值': k,
                    '原始标签': value_labels.get(k, str(k)) if value_labels else str(k),
                    '合并到': v
                }
                for k, v in final_merge_dict.items()
            ])
            st.dataframe(preview_df)

        return final_merge_dict

    def merge_multiple_variables(dataframe, vars_list, operation='mean'):
        """合并多个变量计算综合指标"""
        try:
            # 检查变量是否存在
            valid_vars = [v for v in vars_list if v in dataframe.columns]

            if not valid_vars:
                return None

            # 根据操作类型合并变量
            if operation == 'mean':
                # 计算平均值
                merged_data = dataframe[valid_vars].mean(axis=1, skipna=True)
            elif operation == 'sum':
                # 计算总和
                merged_data = dataframe[valid_vars].sum(axis=1, skipna=True)
            elif operation == 'max':
                # 取最大值
                merged_data = dataframe[valid_vars].max(axis=1, skipna=True)
            elif operation == 'min':
                # 取最小值
                merged_data = dataframe[valid_vars].min(axis=1, skipna=True)
            elif operation == 'first_non_na':
                # 取第一个非空值
                def get_first_non_na(row):
                    for v in valid_vars:
                        if not pd.isna(row[v]):
                            return row[v]
                    return np.nan

                merged_data = dataframe.apply(get_first_non_na, axis=1)
            else:
                return None

            return merged_data

        except Exception as e:
            st.error(f"合并变量出错: {e}")
            return None

    def create_condition_interface(variable_info, value_labels):
        """创建条件筛选界面 - 支持多选值"""
        st.markdown("### 🔍 条件筛选设置")
        st.markdown("**您可以设置条件来筛选需要计算NPS的样本**")

        # 初始化条件列表
        if 'nps_conditions' not in st.session_state:
            st.session_state.nps_conditions = []

        # 添加条件按钮
        if st.button("➕ 添加条件", key="add_condition_btn"):
            st.session_state.nps_conditions.append({"variable": "", "operator": "等于", "values": []})

        # 显示现有条件
        conditions_to_remove = []

        for i, condition in enumerate(st.session_state.nps_conditions):
            st.markdown(f"**条件 {i + 1}:**")
            col1, col2, col3, col4 = st.columns([3, 2, 3, 1])

            with col1:
                # 变量选择
                condition["variable"] = st.selectbox(
                    "变量",
                    options=[""] + list(variable_info.keys()),
                    index=0 if not condition["variable"] else list(variable_info.keys()).index(
                        condition["variable"]) + 1,
                    format_func=lambda x: f"{x}: {variable_info.get(x, '请选择')}" if x else "请选择变量",
                    key=f"cond_var_{i}"
                )

            with col2:
                # 操作符选择
                condition["operator"] = st.selectbox(
                    "操作符",
                    options=["等于", "不等于", "大于", "小于", "大于等于", "小于等于", "包含", "不包含"],
                    index=["等于", "不等于", "大于", "小于", "大于等于", "小于等于", "包含", "不包含"].index(
                        condition["operator"]) if condition["operator"] in ["等于", "不等于", "大于", "小于",
                                                                            "大于等于", "小于等于", "包含",
                                                                            "不包含"] else 0,
                    key=f"cond_op_{i}"
                )

            with col3:
                # 值输入 - 根据操作符和变量类型选择输入方式
                if condition["variable"]:
                    # 获取变量的值标签
                    var_labels = value_labels.get(condition["variable"], {})

                    # 对于"等于"和"不等于"操作符，使用多选
                    if condition["operator"] in ["等于", "不等于"]:
                        # 如果是分类变量且有值标签，提供多选下拉选择
                        if var_labels and len(var_labels) <= 20:
                            # 创建标签到值的反向映射
                            label_to_value = {v: k for k, v in var_labels.items()}

                            # 获取当前选择的标签列表
                            current_labels = []
                            for val in condition.get("values", []):
                                if val in var_labels:
                                    current_labels.append(var_labels[val])
                                else:
                                    # 如果值不在标签中，尝试查找对应的标签
                                    for k, v in var_labels.items():
                                        if str(k) == str(val):
                                            current_labels.append(v)
                                            break

                            # 创建多选框
                            selected_labels = st.multiselect(
                                "值（可多选）",
                                options=list(label_to_value.keys()),
                                default=current_labels,
                                key=f"cond_val_multiselect_{i}"
                            )

                            # 将选择的标签转换回值列表
                            selected_values = [label_to_value[label] for label in selected_labels]
                            condition["values"] = selected_values
                        else:
                            # 数值变量或值标签过多，使用文本输入多个值
                            st.markdown("**输入多个值（用逗号分隔）**")
                            values_text = st.text_input(
                                "值",
                                value=", ".join(map(str, condition.get("values", []))),
                                key=f"cond_val_text_multi_{i}"
                            )
                            # 解析输入的多个值
                            if values_text:
                                values_list = [v.strip() for v in values_text.split(",") if v.strip()]
                                # 尝试转换为数值
                                try:
                                    condition["values"] = [float(v) if '.' in v else int(v) for v in values_list]
                                except:
                                    condition["values"] = values_list
                            else:
                                condition["values"] = []
                    else:
                        # 对于其他操作符（大于、小于等），使用单值输入
                        if var_labels and len(var_labels) <= 20:
                            # 单值选择框
                            current_value = condition.get("values", [""])[0] if condition.get("values") else ""
                            current_label = ""
                            if current_value in var_labels:
                                current_label = var_labels[current_value]
                            elif str(current_value) in var_labels:
                                current_label = var_labels[str(current_value)]
                            else:
                                # 尝试找到对应的标签
                                for k, v in var_labels.items():
                                    if str(k) == str(current_value):
                                        current_label = v
                                        break
                                if not current_label:
                                    current_label = str(current_value)

                            selected_label = st.selectbox(
                                "值",
                                options=[""] + list(var_labels.values()),
                                index=0 if not current_label else list(var_labels.values()).index(
                                    current_label) + 1 if current_label in var_labels.values() else 0,
                                key=f"cond_val_select_single_{i}"
                            )

                            if selected_label:
                                # 找到标签对应的值
                                value_found = False
                                for k, v in var_labels.items():
                                    if v == selected_label:
                                        condition["values"] = [k]
                                        value_found = True
                                        break
                                if not value_found:
                                    condition["values"] = [selected_label]
                            else:
                                condition["values"] = [""]
                        else:
                            # 数值变量，单值输入
                            current_value = condition.get("values", [""])[0] if condition.get("values") else ""
                            value_input = st.text_input(
                                "值",
                                value=str(current_value),
                                key=f"cond_val_text_single_{i}"
                            )
                            condition["values"] = [value_input]
                else:
                    condition["values"] = []

            with col4:
                # 删除按钮
                if st.button("❌", key=f"remove_cond_{i}"):
                    conditions_to_remove.append(i)

        # 删除标记的条件
        for i in sorted(conditions_to_remove, reverse=True):
            st.session_state.nps_conditions.pop(i)

        # 显示条件摘要
        valid_conditions = []
        if st.session_state.nps_conditions:
            st.markdown("**当前条件:**")
            for i, condition in enumerate(st.session_state.nps_conditions):
                if condition["variable"] and condition["values"]:
                    var_name = condition["variable"]
                    var_label = variable_info.get(var_name, var_name)
                    op = condition["operator"]

                    # 处理多值显示
                    if condition["operator"] in ["等于", "不等于"] and len(condition["values"]) > 1:
                        # 对于多值，显示所有值
                        values_display = []
                        for val in condition["values"]:
                            if var_name in value_labels and val in value_labels[var_name]:
                                values_display.append(value_labels[var_name][val])
                            elif var_name in value_labels and str(val) in value_labels[var_name]:
                                values_display.append(value_labels[var_name][str(val)])
                            else:
                                values_display.append(str(val))
                        val_text = ", ".join(values_display)
                        st.text(f"{i + 1}. {var_label} {op} {val_text}")
                    else:
                        # 单值情况
                        val = condition["values"][0] if condition["values"] else ""
                        if var_name in value_labels and val in value_labels[var_name]:
                            val_display = value_labels[var_name][val]
                        elif var_name in value_labels and str(val) in value_labels[var_name]:
                            val_display = value_labels[var_name][str(val)]
                        else:
                            val_display = str(val)
                        st.text(f"{i + 1}. {var_label} {op} {val_display}")

                    valid_conditions.append((condition["variable"], condition["values"], condition["operator"]))

        return valid_conditions

    def display_variable_info(meta):
        """显示变量信息"""
        if hasattr(meta, 'column_names') and hasattr(meta, 'column_labels'):
            st.subheader("📋 变量信息概览")

            # 创建变量信息表格
            var_data = []
            for i, col_name in enumerate(meta.column_names):
                var_label = meta.column_labels[i] if i < len(meta.column_labels) and meta.column_labels[i] else "无标签"
                has_value_labels = col_name in meta.variable_value_labels if hasattr(meta,
                                                                                     'variable_value_labels') else False
                var_data.append({
                    "变量名": col_name,
                    "变量标签": var_label,
                    "是否有值标签": "是" if has_value_labels else "否"
                })

            var_df = pd.DataFrame(var_data)
            st.dataframe(var_df, height=300)

    def display_value_labels(meta, selected_var):
        """显示选定变量的值标签"""
        if hasattr(meta, 'variable_value_labels') and selected_var in meta.variable_value_labels:
            st.subheader(f"📝 {selected_var} 的值标签")

            label_data = []
            for value, label in meta.variable_value_labels[selected_var].items():
                label_data.append({
                    "数值": value,
                    "标签": label
                })

            label_df = pd.DataFrame(label_data)
            st.dataframe(label_df)

    # 主应用逻辑
    if uploaded_file is not None:
        with st.spinner('正在加载数据和元数据...'):
            df, meta = load_data(uploaded_file)

        if df is not None and meta is not None:
            st.sidebar.success("✅ 数据加载成功!")

            # 提取元数据
            variable_info, value_labels = extract_metadata(meta)

            # 在侧边栏添加分析类型选择
            st.sidebar.markdown("### 🔧 分析类型")
            analysis_type = st.sidebar.radio(
                "选择分析类型:",
                ["数据概览", "单变量分析", "交叉分析", "NPS分析", "变量合并工具"],
                key="analysis_type"
            )

            # 数据显示选项
            st.sidebar.markdown("### 📈 数据显示选项")
            show_raw_data = st.sidebar.checkbox("显示原始数据预览")
            show_var_info = st.sidebar.checkbox("显示变量信息")

            if show_raw_data:
                st.subheader("数据预览")
                st.dataframe(df.head(10))

            if show_var_info:
                display_variable_info(meta)

                # 选择变量查看详细值标签
                if variable_info:
                    selected_var = st.selectbox(
                        "选择变量查看值标签:",
                        options=list(variable_info.keys()),
                        format_func=lambda x: f"{x}: {variable_info[x]}",
                        key="value_label_viewer"
                    )
                    display_value_labels(meta, selected_var)

            # 根据分析类型显示不同内容
            if analysis_type == "数据概览":
                st.markdown("## 📊 数据概览")

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("总样本数", len(df))
                col2.metric("总变量数", len(df.columns))

                # 计算数据完整性
                completeness = (1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
                col3.metric("数据完整性", f"{completeness:.1f}%")

                memory_usage = df.memory_usage(deep=True).sum() / 1024 / 1024
                col4.metric("内存使用", f"{memory_usage:.1f} MB")

                # 显示缺失值最多的变量
                missing_counts = df.isnull().sum().sort_values(ascending=False)
                if missing_counts.max() > 0:
                    st.subheader("缺失值分析")
                    missing_df = pd.DataFrame({
                        '变量名': missing_counts.index[:10],
                        '缺失值数量': missing_counts.values[:10],
                        '缺失率%': (missing_counts.values[:10] / len(df) * 100).round(1)
                    })
                    st.dataframe(missing_df)

                    # 缺失值可视化
                    fig, ax = plt.subplots(figsize=(10, 6))
                    missing_counts[:10].plot(kind='bar', ax=ax, color='salmon')
                    ax.set_title('缺失值最多的前10个变量', fontsize=14)
                    ax.set_xlabel('变量名')
                    ax.set_ylabel('缺失值数量')
                    plt.xticks(rotation=45, ha='right')
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()

                # 变量类型统计
                st.subheader("变量类型统计")
                dtype_counts = df.dtypes.value_counts()
                dtype_df = pd.DataFrame({
                    '数据类型': dtype_counts.index.astype(str),
                    '数量': dtype_counts.values
                })
                st.dataframe(dtype_df)

                # 数据预览
                st.subheader("数据分布预览")
                st.dataframe(df.describe(include='all').T)

            elif analysis_type == "单变量分析":
                st.markdown("## 📈 单变量统计分析")

                if variable_info:
                    # 选择分析变量
                    selected_var = st.selectbox(
                        "选择要分析的变量:",
                        options=list(variable_info.keys()),
                        format_func=lambda x: f"{x}: {variable_info[x]}",
                        key="single_var_selector"
                    )

                    if selected_var:
                        # 合并选项
                        with st.expander("🔧 类别合并设置", expanded=False):
                            st.markdown("**您可以在此合并变量的类别，然后进行分析**")

                            # 获取变量的唯一值
                            unique_values = df[selected_var].dropna().unique()

                            # 获取值标签
                            var_value_labels = value_labels.get(selected_var, {})

                            # 创建合并界面
                            merge_dict = create_merge_interface(
                                selected_var,
                                unique_values,
                                var_value_labels,
                                df
                            )

                        # 应用值标签选项
                        apply_labels = st.checkbox("应用值标签", value=True, key="apply_labels_single")

                        # 执行单变量分析
                        stats, freq_table = analyze_single_variable(df, selected_var, value_labels, variable_info,
                                                                    merge_dict, apply_labels)

                        if stats:
                            # 显示统计摘要
                            st.subheader(f"📊 {variable_info[selected_var]} 统计摘要")

                            # 创建统计表格
                            stats_df = pd.DataFrame(list(stats.items()), columns=['统计指标', '值'])
                            st.dataframe(stats_df)

                            # 判断变量类型
                            data = df[selected_var].copy()
                            if merge_dict:
                                data = data.apply(lambda x: merge_dict.get(x, x))
                            if apply_labels and selected_var in value_labels:
                                data = data.apply(lambda x: value_labels[selected_var].get(x, x))
                            data = data.dropna()

                            is_numeric = pd.api.types.is_numeric_dtype(df[selected_var])

                            if freq_table is not None:
                                # 显示频数表
                                st.subheader("频数分布")
                                st.dataframe(freq_table)

                                # 可视化
                                col1, col2 = st.columns(2)

                                with col1:
                                    # 条形图
                                    fig1, ax1 = plt.subplots(figsize=(10, 6))
                                    bars = ax1.bar(freq_table.iloc[:, 0].astype(str), freq_table['频数'])
                                    ax1.set_title(f'{variable_info[selected_var]} 频数分布', fontsize=14)
                                    ax1.set_xlabel('类别')
                                    ax1.set_ylabel('频数')
                                    plt.xticks(rotation=45, ha='right')

                                    # 添加数值标签
                                    for bar in bars:
                                        height = bar.get_height()
                                        ax1.text(bar.get_x() + bar.get_width() / 2., height,
                                                 f'{int(height)}',
                                                 ha='center', va='bottom')

                                    plt.tight_layout()
                                    st.pyplot(fig1)
                                    plt.close()

                                with col2:
                                    # 饼图
                                    fig2, ax2 = plt.subplots(figsize=(8, 8))
                                    # 只显示前10个类别，避免饼图过于拥挤
                                    if len(freq_table) > 10:
                                        top_freq = freq_table.head(10)
                                        other_sum = freq_table['频数'][10:].sum()
                                        other_pct = freq_table['百分比%'][10:].sum()
                                        top_freq = pd.concat([top_freq, pd.DataFrame({
                                            '类别': ['其他'],
                                            '频数': [other_sum],
                                            '百分比%': [other_pct]
                                        })])
                                    else:
                                        top_freq = freq_table

                                    ax2.pie(top_freq['频数'], labels=top_freq.iloc[:, 0].astype(str), autopct='%1.1f%%')
                                    ax2.set_title(f'{variable_info[selected_var]} 百分比分布', fontsize=14)
                                    st.pyplot(fig2)
                                    plt.close()

                            elif is_numeric and len(data) > 0:
                                # 数值变量可视化
                                st.subheader("数据分布可视化")

                                col1, col2 = st.columns(2)

                                with col1:
                                    # 直方图
                                    fig1, ax1 = plt.subplots(figsize=(10, 6))
                                    try:
                                        numeric_data = pd.to_numeric(data, errors='coerce').dropna()
                                        ax1.hist(numeric_data, bins=30, edgecolor='black', alpha=0.7)
                                        ax1.set_title(f'{variable_info[selected_var]} 分布直方图', fontsize=14)
                                        ax1.set_xlabel('数值')
                                        ax1.set_ylabel('频数')
                                        plt.tight_layout()
                                        st.pyplot(fig1)
                                        plt.close()
                                    except:
                                        st.warning("无法生成直方图，数据可能不是数值类型")

                                with col2:
                                    # 箱线图
                                    fig2, ax2 = plt.subplots(figsize=(10, 6))
                                    try:
                                        numeric_data = pd.to_numeric(data, errors='coerce').dropna()
                                        ax2.boxplot(numeric_data, vert=False)
                                        ax2.set_title(f'{variable_info[selected_var]} 箱线图', fontsize=14)
                                        ax2.set_xlabel('数值')
                                        plt.tight_layout()
                                        st.pyplot(fig2)
                                        plt.close()
                                    except:
                                        st.warning("无法生成箱线图，数据可能不是数值类型")

                        else:
                            st.warning("无法分析该变量，请检查变量数据。")

            elif analysis_type == "交叉分析":
                st.markdown("## 🔍 交叉维度分析")

                if variable_info:
                    # 选择变量
                    col1, col2 = st.columns(2)

                    with col1:
                        row_options = list(variable_info.keys())
                        row_var = st.selectbox(
                            "选择行变量:",
                            options=row_options,
                            format_func=lambda x: f"{x}: {variable_info[x]}",
                            key="row_var"
                        )

                    with col2:
                        col_options = list(variable_info.keys())
                        col_var = st.selectbox(
                            "选择列变量:",
                            options=col_options,
                            format_func=lambda x: f"{x}: {variable_info[x]}",
                            key="col_var"
                        )

                    # 合并选项
                    st.markdown("### 🔧 行列合并设置")

                    col3, col4 = st.columns(2)

                    with col3:
                        st.markdown("**行变量合并设置**")
                        row_merge_dict = None
                        if st.checkbox("合并行变量类别", key="row_merge_check"):
                            # 获取行变量的唯一值
                            row_unique_values = df[row_var].dropna().unique()
                            row_value_labels = value_labels.get(row_var, {})

                            row_merge_dict = create_merge_interface(
                                row_var,
                                row_unique_values,
                                row_value_labels,
                                df
                            )

                    with col4:
                        st.markdown("**列变量合并设置**")
                        col_merge_dict = None
                        if st.checkbox("合并列变量类别", key="col_merge_check"):
                            # 获取列变量的唯一值
                            col_unique_values = df[col_var].dropna().unique()
                            col_value_labels = value_labels.get(col_var, {})

                            col_merge_dict = create_merge_interface(
                                col_var,
                                col_unique_values,
                                col_value_labels,
                                df
                            )

                    # 分析选项
                    st.markdown("### 📊 分析选项")
                    col5, col6, col7 = st.columns(3)
                    with col5:
                        normalize_option = st.selectbox(
                            "标准化选项:",
                            options=[False, 'index', 'columns', 'all'],
                            format_func=lambda x: {
                                False: '计数',
                                'index': '行百分比',
                                'columns': '列百分比',
                                'all': '总百分比'
                            }[x],
                            key="normalize_option"
                        )

                    with col6:
                        apply_labels = st.checkbox("应用值标签", value=True, key="apply_labels_cross")

                    with col7:
                        show_heatmap = st.checkbox("显示热力图", value=True, key="show_heatmap")

                    # 执行分析
                    if row_var and col_var and row_var != col_var:
                        # 创建交叉表
                        crosstab = create_crosstab(
                            df, row_var, col_var,
                            normalize_option,
                            row_merge_dict,
                            col_merge_dict,
                            apply_labels,
                            value_labels
                        )

                        if crosstab is not None and not crosstab.empty:
                            # 显示交叉表
                            st.subheader(f"交叉分析表: {variable_info[row_var]} × {variable_info[col_var]}")

                            # 卡方检验
                            chi2, p_value, dof = perform_chi2_test(
                                df, row_var, col_var,
                                row_merge_dict,
                                col_merge_dict
                            )
                            if p_value is not None:
                                st.info(f"卡方检验: χ² = {chi2:.3f}, p值 = {p_value:.4f}, 自由度 = {dof}")
                                if p_value < 0.05:
                                    st.success("✅ 两个变量之间存在显著关联 (p < 0.05)")
                                else:
                                    st.warning("❌ 两个变量之间没有显著关联 (p ≥ 0.05)")

                            # 显示表格
                            st.dataframe(crosstab.style.format("{:.1f}" if normalize_option else "{:.0f}"))

                            # 显示热力图
                            if show_heatmap and len(crosstab) > 1 and len(crosstab.columns) > 1:
                                st.subheader("热力图可视化")

                                fig, ax = plt.subplots(figsize=(12, 8))

                                if normalize_option:
                                    # 对于百分比数据，使用不同的颜色映射
                                    sns.heatmap(crosstab, annot=True, fmt=".1f", cmap="YlOrRd",
                                                cbar_kws={'label': '百分比 (%)'}, ax=ax)
                                else:
                                    # 对于计数数据
                                    sns.heatmap(crosstab, annot=True, fmt=".0f", cmap="Blues",
                                                cbar_kws={'label': '计数'}, ax=ax)

                                plt.title(f"{variable_info[row_var]} × {variable_info[col_var]}", fontsize=14, pad=20)
                                plt.xticks(rotation=45)
                                plt.yticks(rotation=0)
                                plt.tight_layout()
                                st.pyplot(fig)
                                plt.close()  # 关闭图形释放内存

                            # 统计摘要
                            st.subheader("统计摘要")
                            col8, col9, col10 = st.columns(3)

                            with col8:
                                st.metric("行类别数", len(crosstab))
                                if not normalize_option:
                                    st.metric("有效样本数", int(crosstab.sum().sum()))
                                else:
                                    st.metric("有效样本数", "N/A")

                            with col9:
                                st.metric("列类别数", len(crosstab.columns))
                                missing_count = df[[row_var, col_var]].isnull().sum().sum()
                                st.metric("缺失值数", missing_count)

                            with col10:
                                if not normalize_option:
                                    row_total = crosstab.sum(axis=1)
                                    col_total = crosstab.sum(axis=0)
                                    st.metric("最大行合计", int(row_total.max()))
                                    st.metric("最大列合计", int(col_total.max()))
                                else:
                                    st.metric("数据格式", "百分比")

                        else:
                            st.warning("无法创建交叉表，请检查变量选择和数据完整性。")

                    elif row_var == col_var:
                        st.warning("请选择不同的行变量和列变量。")

            elif analysis_type == "NPS分析":
                st.markdown("## 🎯 NPS (净推荐值) 分析")

                if variable_info:
                    # NPS分析说明
                    with st.expander("ℹ️ NPS分析说明"):
                        st.markdown("""
                        **NPS (Net Promoter Score, 净推荐值)** 是一种用于衡量客户忠诚度的指标。

                        **计算方法:**
                        1. **推荐者 (Promoters)**: 评分9-10分的受访者
                        2. **被动者 (Passives)**: 评分7-8分的受访者  
                        3. **贬损者 (Detractors)**: 评分0-6分的受访者
                        4. **NPS计算公式**: NPS = (推荐者比例 - 贬损者比例) × 100

                        **NPS得分范围**: -100 到 +100
                        - **正数**: 推荐者多于贬损者
                        - **负数**: 贬损者多于推荐者
                        """)

                    # 选择NPS变量
                    nps_mode = st.radio(
                        "选择NPS计算模式:",
                        ["单变量NPS", "多变量合并NPS"],
                        key="nps_mode"
                    )

                    # 条件筛选设置
                    conditions = create_condition_interface(variable_info, value_labels)

                    # 创建用于存储NPS结果的session state
                    nps_results_key = f"nps_results_{nps_mode}_{str(conditions)}"

                    if nps_mode == "单变量NPS":
                        # 单变量NPS
                        nps_var = st.selectbox(
                            "选择NPS变量 (0-10分推荐意愿题):",
                            options=list(variable_info.keys()),
                            format_func=lambda x: f"{x}: {variable_info[x]}",
                            key="nps_var_selector"
                        )

                        if nps_var:
                            # 合并选项
                            with st.expander("🔧 NPS分数合并设置", expanded=False):
                                st.markdown("**您可以在此合并NPS分数，例如将0-10分合并为3组**")

                                # 获取变量的唯一值
                                unique_values = df[nps_var].dropna().unique()

                                # 获取值标签
                                var_value_labels = value_labels.get(nps_var, {})

                                # 创建合并界面
                                nps_merge_dict = create_merge_interface(
                                    nps_var,
                                    unique_values,
                                    var_value_labels,
                                    df
                                )

                            # 计算NPS的按钮
                            if st.button("📊 计算NPS", key="calculate_nps_btn"):
                                with st.spinner("正在计算NPS..."):
                                    # 将条件转换为calculate_nps函数需要的格式
                                    nps_conditions = []
                                    for cond in conditions:
                                        if cond[0] and cond[1]:  # 变量和值都不为空
                                            nps_conditions.append((cond[0], cond[1], cond[2]))

                                    nps_stats, score_dist_df = calculate_nps(df, nps_var, value_labels, nps_merge_dict,
                                                                             nps_conditions)

                                    # 存储结果到session state
                                    st.session_state[nps_results_key] = {
                                        'stats': nps_stats,
                                        'score_dist': score_dist_df,
                                        'conditions': nps_conditions,
                                        'var': nps_var,
                                        'merge_dict': nps_merge_dict
                                    }

                            # 显示NPS结果（如果存在）
                            if nps_results_key in st.session_state:
                                nps_stats = st.session_state[nps_results_key]['stats']
                                score_dist_df = st.session_state[nps_results_key]['score_dist']
                                nps_conditions = st.session_state[nps_results_key]['conditions']

                                if nps_stats:
                                    # 显示条件信息
                                    if nps_conditions:
                                        st.info(f"📋 当前分析条件: {len(nps_conditions)}个条件")
                                        for i, cond in enumerate(nps_conditions):
                                            var_name, vals, op = cond
                                            var_label = variable_info.get(var_name, var_name)
                                            # 处理多值显示
                                            if op in ["等于", "不等于"] and isinstance(vals, list) and len(vals) > 1:
                                                # 显示多个值
                                                val_displays = []
                                                for val in vals:
                                                    if var_name in value_labels and val in value_labels[var_name]:
                                                        val_displays.append(value_labels[var_name][val])
                                                    elif var_name in value_labels and str(val) in value_labels[
                                                        var_name]:
                                                        val_displays.append(value_labels[var_name][str(val)])
                                                    else:
                                                        val_displays.append(str(val))
                                                val_text = ", ".join(val_displays)
                                                st.text(f"  • {var_label} {op} {val_text}")
                                            else:
                                                # 单值情况
                                                val = vals[0] if isinstance(vals, list) and len(vals) > 0 else vals
                                                if var_name in value_labels and val in value_labels[var_name]:
                                                    val_display = value_labels[var_name][val]
                                                elif var_name in value_labels and str(val) in value_labels[var_name]:
                                                    val_display = value_labels[var_name][str(val)]
                                                else:
                                                    val_display = str(val)
                                                st.text(f"  • {var_label} {op} {val_display}")

                                    # 显示NPS结果
                                    st.subheader(f"🎯 {variable_info[nps_var]} - NPS分析结果")

                                    # NPS指标卡片
                                    col1, col2, col3, col4 = st.columns(4)
                                    with col1:
                                        st.metric("NPS得分", f"{nps_stats['NPS得分']}")
                                    with col2:
                                        st.metric("推荐者比例", f"{nps_stats['推荐者比例%']}%")
                                    with col3:
                                        st.metric("被动者比例", f"{nps_stats['被动者比例%']}%")
                                    with col4:
                                        st.metric("贬损者比例", f"{nps_stats['贬损者比例%']}%")

                                    # 详细统计
                                    st.subheader("详细统计")
                                    stats_df = pd.DataFrame(list(nps_stats.items()), columns=['统计指标', '值'])
                                    st.dataframe(stats_df)

                                    # 分数分布
                                    if score_dist_df is not None:
                                        st.subheader("分数分布")
                                        st.dataframe(score_dist_df)

                                        # 可视化
                                        col1, col2 = st.columns(2)

                                        with col1:
                                            # 分数分布条形图
                                            fig1, ax1 = plt.subplots(figsize=(10, 6))
                                            x_pos = np.arange(len(score_dist_df))
                                            # 根据分数设置颜色
                                            colors = []
                                            for score in score_dist_df['分数']:
                                                if score <= 6:
                                                    colors.append('red')
                                                elif score <= 8:
                                                    colors.append('yellow')
                                                else:
                                                    colors.append('green')

                                            bars = ax1.bar(x_pos, score_dist_df['频数'], color=colors)
                                            ax1.set_title('NPS分数分布', fontsize=14)
                                            ax1.set_xlabel('分数')
                                            ax1.set_ylabel('频数')
                                            ax1.set_xticks(x_pos)
                                            ax1.set_xticklabels(score_dist_df['分数'])

                                            # 添加数值标签
                                            for bar in bars:
                                                height = bar.get_height()
                                                ax1.text(bar.get_x() + bar.get_width() / 2., height,
                                                         f'{int(height)}',
                                                         ha='center', va='bottom')

                                            plt.tight_layout()
                                            st.pyplot(fig1)
                                            plt.close()

                                        with col2:
                                            # NPS构成饼图
                                            fig2, ax2 = plt.subplots(figsize=(8, 8))
                                            labels = ['推荐者 (9-10分)', '被动者 (7-8分)', '贬损者 (0-6分)']
                                            sizes = [nps_stats['推荐者数 (9-10分)'],
                                                     nps_stats['被动者数 (7-8分)'],
                                                     nps_stats['贬损者数 (0-6分)']]
                                            colors = ['#4CAF50', '#FFC107', '#F44336']  # 绿, 黄, 红

                                            ax2.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
                                                    startangle=90)
                                            ax2.axis('equal')  # 确保饼图是圆形
                                            ax2.set_title('NPS构成比例', fontsize=14)
                                            st.pyplot(fig2)
                                            plt.close()
                                else:
                                    st.warning("无法计算NPS，请确保选择的变量是0-10分的推荐意愿题。")

                            # 如果没有点击计算按钮，显示提示
                            elif not st.session_state.get(nps_results_key):
                                st.info("👆 请先点击上面的'计算NPS'按钮")

                    else:
                        # 多变量合并NPS
                        st.markdown("### 选择多个NPS变量进行合并计算")

                        selected_vars = st.multiselect(
                            "选择多个NPS变量 (0-10分推荐意愿题):",
                            options=list(variable_info.keys()),
                            format_func=lambda x: f"{x}: {variable_info[x]}",
                            key="nps_multivar_selector"
                        )

                        if selected_vars:
                            # 选择合并方式
                            merge_operation = st.selectbox(
                                "选择变量合并方式:",
                                options=['mean', 'sum', 'max', 'min', 'first_non_na'],
                                format_func=lambda x: {
                                    'mean': '平均值',
                                    'sum': '求和',
                                    'max': '最大值',
                                    'min': '最小值',
                                    'first_non_na': '第一个非空值'
                                }[x],
                                key="nps_merge_operation"
                            )

                            # 合并选项
                            with st.expander("🔧 合并后分数设置", expanded=False):
                                st.markdown("**您可以对合并后的分数进行进一步分组**")

                                # 先基于完整数据计算合并变量以获取唯一值
                                merged_nps_data_temp = merge_multiple_variables(df, selected_vars, merge_operation)
                                if merged_nps_data_temp is not None:
                                    temp_df = pd.DataFrame({'merged_nps': merged_nps_data_temp})

                                    # 获取唯一值
                                    unique_values = temp_df['merged_nps'].dropna().unique()

                                    # 创建合并界面
                                    nps_merge_dict = create_merge_interface(
                                        'merged_nps',
                                        unique_values,
                                        None,
                                        temp_df
                                    )
                                else:
                                    nps_merge_dict = {}
                                    st.warning("无法创建临时数据用于合并设置")

                            # 计算NPS的按钮
                            if st.button("📊 计算合并NPS", key="calculate_merged_nps_btn"):
                                with st.spinner("正在计算合并NPS..."):
                                    # 应用条件筛选
                                    if conditions:
                                        # 将条件转换为calculate_nps函数需要的格式
                                        nps_conditions = []
                                        for cond in conditions:
                                            if cond[0] and cond[1]:  # 变量和值都不为空
                                                nps_conditions.append((cond[0], cond[1], cond[2]))

                                        # 先筛选数据
                                        filtered_df = df.copy()
                                        for cond_var, cond_values, cond_operator in nps_conditions:
                                            if cond_var not in filtered_df.columns:
                                                continue

                                            # 确保cond_values是列表
                                            if not isinstance(cond_values, list):
                                                cond_values = [cond_values]

                                            # 根据操作符筛选数据
                                            if cond_operator == "等于":
                                                # 使用isin处理多值条件
                                                filtered_df = filtered_df[filtered_df[cond_var].isin(cond_values)]
                                            elif cond_operator == "不等于":
                                                # 使用~isin处理多值条件
                                                filtered_df = filtered_df[~filtered_df[cond_var].isin(cond_values)]
                                            elif cond_operator == "大于":
                                                # 对于数值比较，使用第一个值
                                                if cond_values:
                                                    try:
                                                        val = float(cond_values[0])
                                                        filtered_df = filtered_df[filtered_df[cond_var] > val]
                                                    except:
                                                        st.warning(
                                                            f"条件值 '{cond_values[0]}' 无法转换为数值，跳过此条件")
                                            elif cond_operator == "小于":
                                                if cond_values:
                                                    try:
                                                        val = float(cond_values[0])
                                                        filtered_df = filtered_df[filtered_df[cond_var] < val]
                                                    except:
                                                        st.warning(
                                                            f"条件值 '{cond_values[0]}' 无法转换为数值，跳过此条件")
                                            elif cond_operator == "大于等于":
                                                if cond_values:
                                                    try:
                                                        val = float(cond_values[0])
                                                        filtered_df = filtered_df[filtered_df[cond_var] >= val]
                                                    except:
                                                        st.warning(
                                                            f"条件值 '{cond_values[0]}' 无法转换为数值，跳过此条件")
                                            elif cond_operator == "小于等于":
                                                if cond_values:
                                                    try:
                                                        val = float(cond_values[0])
                                                        filtered_df = filtered_df[filtered_df[cond_var] <= val]
                                                    except:
                                                        st.warning(
                                                            f"条件值 '{cond_values[0]}' 无法转换为数值，跳过此条件")
                                            elif cond_operator == "包含":
                                                # 文本包含，只取第一个值
                                                if cond_values:
                                                    filtered_df = filtered_df[
                                                        filtered_df[cond_var].astype(str).str.contains(
                                                            str(cond_values[0]), na=False)]
                                            elif cond_operator == "不包含":
                                                if cond_values:
                                                    filtered_df = filtered_df[
                                                        ~filtered_df[cond_var].astype(str).str.contains(
                                                            str(cond_values[0]), na=False)]

                                        if len(filtered_df) == 0:
                                            st.warning("条件筛选后无数据，请调整条件。")
                                            nps_stats, score_dist_df = None, None
                                        else:
                                            # 在筛选后的数据上重新计算合并NPS数据
                                            merged_nps_data_filtered = merge_multiple_variables(filtered_df,
                                                                                                selected_vars,
                                                                                                merge_operation)
                                            if merged_nps_data_filtered is not None:
                                                # 创建包含合并后分数的DataFrame
                                                temp_df_filtered = pd.DataFrame(
                                                    {'merged_nps': merged_nps_data_filtered})
                                                # 使用calculate_nps函数计算NPS
                                                nps_stats, score_dist_df = calculate_nps(temp_df_filtered, 'merged_nps',
                                                                                         {}, nps_merge_dict)
                                            else:
                                                nps_stats, score_dist_df = None, None
                                    else:
                                        # 没有条件，直接在完整数据上计算
                                        merged_nps_data_full = merge_multiple_variables(df, selected_vars,
                                                                                        merge_operation)
                                        if merged_nps_data_full is not None:
                                            temp_df_full = pd.DataFrame({'merged_nps': merged_nps_data_full})
                                            nps_stats, score_dist_df = calculate_nps(temp_df_full, 'merged_nps', {},
                                                                                     nps_merge_dict)
                                        else:
                                            nps_stats, score_dist_df = None, None

                                    # 存储结果到session state
                                    st.session_state[nps_results_key] = {
                                        'stats': nps_stats,
                                        'score_dist': score_dist_df,
                                        'conditions': conditions,
                                        'vars': selected_vars,
                                        'merge_operation': merge_operation,
                                        'merge_dict': nps_merge_dict
                                    }

                            # 显示NPS结果（如果存在）
                            if nps_results_key in st.session_state:
                                nps_stats = st.session_state[nps_results_key]['stats']
                                score_dist_df = st.session_state[nps_results_key]['score_dist']

                                if nps_stats:
                                    # 显示条件信息
                                    if conditions:
                                        st.info(f"📋 当前分析条件: {len(conditions)}个条件")
                                        for i, cond in enumerate(conditions):
                                            if cond[0] and cond[1]:
                                                var_name = cond[0]
                                                vals = cond[1]
                                                op = cond[2]
                                                var_label = variable_info.get(var_name, var_name)

                                                # 处理多值显示
                                                if op in ["等于", "不等于"] and isinstance(vals, list) and len(
                                                        vals) > 1:
                                                    # 显示多个值
                                                    val_displays = []
                                                    for val in vals:
                                                        if var_name in value_labels and val in value_labels[var_name]:
                                                            val_displays.append(value_labels[var_name][val])
                                                        elif var_name in value_labels and str(val) in value_labels[
                                                            var_name]:
                                                            val_displays.append(value_labels[var_name][str(val)])
                                                        else:
                                                            val_displays.append(str(val))
                                                    val_text = ", ".join(val_displays)
                                                    st.text(f"  • {var_label} {op} {val_text}")
                                                else:
                                                    # 单值情况
                                                    val = vals[0] if isinstance(vals, list) and len(vals) > 0 else vals
                                                    if var_name in value_labels and val in value_labels[var_name]:
                                                        val_display = value_labels[var_name][val]
                                                    elif var_name in value_labels and str(val) in value_labels[
                                                        var_name]:
                                                        val_display = value_labels[var_name][str(val)]
                                                    else:
                                                        val_display = str(val)
                                                    st.text(f"  • {var_label} {op} {val_display}")

                                    # 显示NPS结果
                                    st.subheader(f"🎯 多变量合并NPS分析结果")

                                    # 显示合并的变量
                                    var_labels = [f"{var}: {variable_info.get(var, var)}" for var in selected_vars]
                                    st.info(
                                        f"**合并的变量:** {', '.join(var_labels)} | **合并方式:** {merge_operation}")

                                    # NPS指标卡片
                                    col1, col2, col3, col4 = st.columns(4)
                                    with col1:
                                        st.metric("NPS得分", f"{nps_stats['NPS得分']}")
                                    with col2:
                                        st.metric("推荐者比例", f"{nps_stats['推荐者比例%']}%")
                                    with col3:
                                        st.metric("被动者比例", f"{nps_stats['被动者比例%']}%")
                                    with col4:
                                        st.metric("贬损者比例", f"{nps_stats['贬损者比例%']}%")

                                    # 详细统计
                                    st.subheader("详细统计")
                                    stats_df = pd.DataFrame(list(nps_stats.items()), columns=['统计指标', '值'])
                                    st.dataframe(stats_df)

                                    # 分数分布
                                    if score_dist_df is not None:
                                        st.subheader("分数分布")
                                        st.dataframe(score_dist_df)

                                        # 可视化
                                        col1, col2 = st.columns(2)

                                        with col1:
                                            # 分数分布条形图
                                            fig1, ax1 = plt.subplots(figsize=(10, 6))
                                            x_pos = np.arange(len(score_dist_df))
                                            # 根据分数设置颜色
                                            colors = []
                                            for score in score_dist_df['分数']:
                                                if score <= 6:
                                                    colors.append('red')
                                                elif score <= 8:
                                                    colors.append('yellow')
                                                else:
                                                    colors.append('green')

                                            bars = ax1.bar(x_pos, score_dist_df['频数'], color=colors)
                                            ax1.set_title('NPS分数分布', fontsize=14)
                                            ax1.set_xlabel('分数')
                                            ax1.set_ylabel('频数')
                                            ax1.set_xticks(x_pos)
                                            ax1.set_xticklabels(score_dist_df['分数'])

                                            # 添加数值标签
                                            for bar in bars:
                                                height = bar.get_height()
                                                ax1.text(bar.get_x() + bar.get_width() / 2., height,
                                                         f'{int(height)}',
                                                         ha='center', va='bottom')

                                            plt.tight_layout()
                                            st.pyplot(fig1)
                                            plt.close()

                                        with col2:
                                            # NPS构成饼图
                                            fig2, ax2 = plt.subplots(figsize=(8, 8))
                                            labels = ['推荐者 (9-10分)', '被动者 (7-8分)', '贬损者 (0-6分)']
                                            sizes = [nps_stats['推荐者数 (9-10分)'],
                                                     nps_stats['被动者数 (7-8分)'],
                                                     nps_stats['贬损者数 (0-6分)']]
                                            colors = ['#4CAF50', '#FFC107', '#F44336']  # 绿, 黄, 红

                                            ax2.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
                                                    startangle=90)
                                            ax2.axis('equal')  # 确保饼图是圆形
                                            ax2.set_title('NPS构成比例', fontsize=14)
                                            st.pyplot(fig2)
                                            plt.close()

                                # 如果没有点击计算按钮，显示提示
                                elif not st.session_state.get(nps_results_key):
                                    st.info("👆 请先点击上面的'计算合并NPS'按钮")
                            else:
                                st.info("👆 请先点击上面的'计算合并NPS'按钮")
                        else:
                            st.warning("请选择至少一个NPS变量。")

            elif analysis_type == "变量合并工具":
                st.markdown("## 🔧 变量合并工具")

                if variable_info:
                    st.markdown("""
                    ### 变量合并功能

                    您可以在此工具中：
                    1. **合并多个变量**：将多个变量合并为一个综合指标
                    2. **合并变量类别**：将变量的多个类别合并为少数几个大类
                    3. **创建新变量**：基于现有变量创建新的衍生变量
                    """)

                    # 选择合并类型
                    merge_type = st.radio(
                        "选择合并类型:",
                        ["合并多个变量", "合并变量类别", "创建衍生变量"],
                        key="merge_type"
                    )

                    if merge_type == "合并多个变量":
                        st.markdown("### 合并多个变量")

                        selected_vars = st.multiselect(
                            "选择要合并的变量:",
                            options=list(variable_info.keys()),
                            format_func=lambda x: f"{x}: {variable_info[x]}",
                            key="merge_vars_selector"
                        )

                        if selected_vars:
                            # 选择合并方式
                            merge_operation = st.selectbox(
                                "选择合并方式:",
                                options=['mean', 'sum', 'max', 'min', 'first_non_na'],
                                format_func=lambda x: {
                                    'mean': '平均值',
                                    'sum': '求和',
                                    'max': '最大值',
                                    'min': '最小值',
                                    'first_non_na': '第一个非空值'
                                }[x],
                                key="merge_vars_operation"
                            )

                            # 新变量名称
                            new_var_name = st.text_input("新变量名称:", value="merged_variable")

                            if st.button("执行合并"):
                                merged_data = merge_multiple_variables(df, selected_vars, merge_operation)

                                if merged_data is not None:
                                    # 添加到DataFrame
                                    df[new_var_name] = merged_data

                                    # 更新变量信息
                                    variable_info[
                                        new_var_name] = f"合并变量: {merge_operation} of {', '.join(selected_vars)}"

                                    st.success(f"✅ 变量合并成功！新变量 '{new_var_name}' 已添加到数据中。")

                                    # 显示新变量统计
                                    st.subheader("新变量统计")
                                    stats, freq_table = analyze_single_variable(df, new_var_name, {}, variable_info)

                                    if stats:
                                        stats_df = pd.DataFrame(list(stats.items()), columns=['统计指标', '值'])
                                        st.dataframe(stats_df)

                    elif merge_type == "合并变量类别":
                        st.markdown("### 合并变量类别")

                        selected_var = st.selectbox(
                            "选择要合并类别的变量:",
                            options=list(variable_info.keys()),
                            format_func=lambda x: f"{x}: {variable_info[x]}",
                            key="merge_categories_var"
                        )

                        if selected_var:
                            # 获取变量的唯一值
                            unique_values = df[selected_var].dropna().unique()

                            # 获取值标签
                            var_value_labels = value_labels.get(selected_var, {})

                            # 创建合并界面
                            merge_dict = create_merge_interface(selected_var, unique_values, var_value_labels, df)

                            # 新变量名称
                            new_var_name = st.text_input("新变量名称:", value=f"{selected_var}_merged")

                            if st.button("执行类别合并"):
                                if merge_dict:
                                    # 创建新变量
                                    df[new_var_name] = df[selected_var].apply(lambda x: merge_dict.get(x, x))

                                    # 更新变量信息
                                    variable_info[new_var_name] = f"{variable_info[selected_var]} (合并后)"

                                    st.success(f"✅ 类别合并成功！新变量 '{new_var_name}' 已添加到数据中。")

                                    # 显示合并前后对比
                                    col1, col2 = st.columns(2)

                                    with col1:
                                        st.subheader("原始变量频数")
                                        original_counts = df[selected_var].value_counts()
                                        original_df = pd.DataFrame({
                                            '原始值': original_counts.index,
                                            '频数': original_counts.values,
                                            '百分比%': (original_counts.values / len(df) * 100).round(2)
                                        })
                                        st.dataframe(original_df)

                                    with col2:
                                        st.subheader("合并后变量频数")
                                        merged_counts = df[new_var_name].value_counts()
                                        merged_df = pd.DataFrame({
                                            '合并后类别': merged_counts.index,
                                            '频数': merged_counts.values,
                                            '百分比%': (merged_counts.values / len(df) * 100).round(2)
                                        })
                                        st.dataframe(merged_df)

                    elif merge_type == "创建衍生变量":
                        st.markdown("### 创建衍生变量")

                        st.markdown("""
                        您可以基于现有变量创建新的衍生变量。

                        例如：
                        - 将连续变量分段（如年龄分段）
                        - 计算比率或指数
                        - 创建虚拟变量（哑变量）
                        """)

                        # 选择基础变量
                        base_var = st.selectbox(
                            "选择基础变量:",
                            options=list(variable_info.keys()),
                            format_func=lambda x: f"{x}: {variable_info[x]}",
                            key="derived_base_var"
                        )

                        if base_var:
                            # 选择衍生类型
                            derived_type = st.selectbox(
                                "选择衍生类型:",
                                options=['分段', '标准化', '虚拟变量'],
                                key="derived_type"
                            )

                            new_var_name = st.text_input("新变量名称:", value=f"{base_var}_derived")

                            if derived_type == '分段':
                                st.markdown("**设置分段规则**")

                                # 自动检测分段
                                if st.button("自动检测分段"):
                                    # 基于分位数自动分段
                                    data = df[base_var].dropna()
                                    if len(data) > 0:
                                        percentiles = [0, 25, 50, 75, 100]
                                        cut_points = np.percentile(data, percentiles)
                                        st.info(f"自动分段点: {cut_points}")

                                # 手动设置分段
                                st.markdown("**或手动设置分段**")
                                num_segments = st.number_input("分段数量:", min_value=2, max_value=10, value=3)

                                segments = []
                                for i in range(num_segments):
                                    col1, col2 = st.columns(2)
                                    with col1:
                                        seg_name = st.text_input(f"段{i + 1}名称:", value=f"段{i + 1}")
                                    with col2:
                                        if i == 0:
                                            min_val = st.number_input(f"最小值:", value=float(df[base_var].min()))
                                            max_val = st.number_input(f"最大值:",
                                                                      value=float(df[base_var].quantile(0.33)))
                                        elif i == num_segments - 1:
                                            min_val = st.number_input(f"最小值:",
                                                                      value=float(df[base_var].quantile(0.67)))
                                            max_val = st.number_input(f"最大值:", value=float(df[base_var].max()))
                                        else:
                                            min_val = st.number_input(f"最小值:", value=float(
                                                df[base_var].quantile(i / num_segments)))
                                            max_val = st.number_input(f"最大值:", value=float(
                                                df[base_var].quantile((i + 1) / num_segments)))

                                    segments.append({
                                        'name': seg_name,
                                        'min': min_val,
                                        'max': max_val
                                    })

                                if st.button("创建分段变量"):
                                    # 创建分段变量
                                    def segment_value(x):
                                        for seg in segments:
                                            if seg['min'] <= x <= seg['max']:
                                                return seg['name']
                                        return np.nan

                                    df[new_var_name] = df[base_var].apply(segment_value)
                                    variable_info[new_var_name] = f"{variable_info[base_var]} (分段)"
                                    st.success(f"✅ 分段变量 '{new_var_name}' 已创建！")

        else:
            st.error("数据加载失败，请检查文件格式。")

    else:
        # 显示使用说明
        show_instructions()

    # 页脚
    st.markdown("---")
    st.markdown(
        "**通用SPSS数据分析仪表板** | 使用Streamlit构建 | "
        "数据可视化与统计分析工具"
    )


def show_instructions():
    """显示使用说明"""
    st.markdown("""
    ## 📋 使用说明

    ### 通用SPSS文件分析工具

    这个应用可以自动读取任何SPSS (.sav) 文件的变量标签和值标签，无需预先配置。

    **主要功能:**

    #### 1. 📊 数据概览
    - 数据基本信息统计
    - 缺失值分析
    - 变量类型统计
    - 数据分布预览

    #### 2. 📈 单变量分析
    - 分类变量：频数表、百分比、条形图、饼图
    - 数值变量：描述性统计、直方图、箱线图
    - **支持类别合并**：可以将多个类别合并为少数几个大类
    - **支持应用值标签**：可以将数值代码转换为对应的文字标签

    #### 3. 🔍 交叉分析  
    - 创建交叉频数表
    - 百分比分析（行百分比、列百分比、总百分比）
    - 卡方独立性检验
    - 热力图可视化
    - **支持行列合并**：可以分别合并行和列的类别
    - **支持应用值标签**：可以将数值代码转换为对应的文字标签

    #### 4. 🎯 NPS分析
    - 自动计算净推荐值 (NPS)
    - NPS构成分析（推荐者/被动者/贬损者）
    - 分数分布可视化
    - **支持条件筛选**：可以根据多个条件筛选样本进行计算
    - **支持单变量NPS**：计算单个NPS变量的得分
    - **支持多变量合并NPS**：可以将多个NPS题合并计算综合NPS
    - **支持分数合并**：可以自定义NPS分组标准

    #### 5. 🔧 变量合并工具
    - **合并多个变量**：将多个变量合并为一个综合指标（平均值、求和、最大值等）
    - **合并变量类别**：将变量的多个类别合并为少数几个大类
    - **创建衍生变量**：基于现有变量创建新的衍生变量（分段、标准化、虚拟变量等）

    **使用步骤:**

    1. **上传数据**: 在左侧边栏上传您的SPSS (.sav) 数据文件
    2. **选择分析类型**: 从5种分析类型中选择
    3. **配置分析选项**: 根据选择的分析类型配置相应参数
    4. **使用合并功能**: 在需要时使用类别合并或变量合并功能
    5. **查看结果**: 查看统计表格、可视化图表和分析结论

    ## 🔍 新增NPS条件筛选功能

    ### 条件筛选示例：
    - **计算某品牌用户的NPS**: 品牌变量=苹果
    - **计算某年龄段用户的NPS**: 年龄变量=26-35岁
    - **计算同时满足多个条件的NPS**: 品牌=华为 AND 年龄=18-25岁 AND 性别=女
    - **计算排除某些用户的NPS**: 职业不等于学生
    - **计算数值条件NPS**: 收入大于5000

    ### 支持的操作符：
    - **等于**：变量等于某个值
    - **不等于**：变量不等于某个值
    - **大于/小于**：数值变量比较
    - **大于等于/小于等于**：数值变量比较
    - **包含/不包含**：文本变量包含或不包含特定字符串

    ### 新增多选功能：
    - **等于/不等于操作符支持多选值**：可以同时选择多个值，例如：品牌=苹果,华为,小米
    - **其他操作符仍为单值输入**：大于、小于等操作符保持单值输入

    ## ⚠️ 注意事项

    - 确保SPSS文件包含完整的变量标签和值标签
    - 大型文件可能需要更长的加载时间
    - 某些特殊格式可能不被完全支持
    - 合并操作会创建新变量，不会修改原始数据
    - 条件筛选时，请确保条件变量和值类型匹配
    - NPS计算需要点击计算按钮后才会更新结果
    - 多变量合并NPS时，条件筛选会先筛选数据，然后在筛选后的数据上计算合并分数
    """)


# 运行主函数
if __name__ == "__main__":
    main()