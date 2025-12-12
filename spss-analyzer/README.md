# SPSS数据分析仪表板

这是一个通用的SPSS数据综合分析工具，基于Streamlit构建。

## 功能特点

- 📊 **数据概览**：查看数据基本信息、缺失值分析
- 📈 **单变量分析**：分类/数值变量的统计分析
- 🔍 **交叉分析**：创建交叉表、卡方检验、热力图
- 🎯 **NPS分析**：净推荐值计算，支持条件筛选
- 🔧 **变量合并工具**：合并变量和类别

## 如何使用

1. 上传您的SPSS (.sav) 数据文件
2. 选择分析类型
3. 配置分析选项
4. 查看分析结果

## 在线使用

通过以下链接在线使用：https://your-app-name.streamlit.app

## 本地运行

```bash
# 克隆项目
git clone https://github.com/your-username/spss-analyzer.git

# 进入目录
cd spss-analyzer

# 安装依赖
pip install -r requirements.txt

# 运行应用
streamlit run app.py