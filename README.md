# Edge AI Temperature Prediction Workbench

This repository contains a Python workbench for an edge-side temperature prediction project. It includes scripts for CSV batch visualization, data slicing, feature engineering, model training, model evaluation, ONNX conversion, quantization comparison, and post-processing validation.

The project was built around a multi-sensor time-series modeling workflow:

- Multi-channel sensor data preprocessing and visualization
- Feature engineering for thermal field and temporal dynamics
- LightGBM-based abnormal cookware detection
- Conv-GRU / LSTM-based panel temperature and power prediction
- Keras-to-ONNX conversion for PC-side validation
- Quantization comparison and deployment-oriented validation

## Repository Scope

Only Python source scripts are included in this public repository. The following materials are intentionally excluded:

- Raw experimental data
- Model weights and generated deployment artifacts
- Training logs
- Local cache files
- Handover documents
- Embedded firmware projects
- Any non-public business documents

## Main Script Groups

### Data Visualization

- `1.5csv批处理可视化版.py`
- `1.6csv批处理可视化版_仅面板.py`
- `2.全局数据总览可视化.py`
- `2.样本可视化脚本.py`

### Data Processing and Feature Engineering

- `2.5数据切割.py`
- `3.特征生成0413.py`
- `3.特征生成0422.py`
- `特征实验0528.py`
- `特征分析_v0528.py`

### Model Training and Evaluation

- `4.模型训练最新版.py`
- `模型实验0519-6.py`
- `6.模型评价脚本.py`
- `compare_best_vs_current.py`
- `postprocess_validate.py`

### Deployment-Oriented Conversion

- `5.模型部署转换.py`
- `6.转换为ONNX格式_PC端部署.py`
- `7.量化精度对比验证.py`

## Notes

Some scripts retain local path constants from the original research environment. Before running them, update input and output paths according to your local dataset layout.

This repository is intended as a portfolio artifact to demonstrate the engineering workflow and algorithm implementation experience of an edge AI temperature prediction project.

