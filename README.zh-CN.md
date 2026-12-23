# Qwen4-Thor Tools

[English](README.md) · [引擎](https://github.com/thomas-hiddenpeak/qwen4-thor) · [贡献指南](CONTRIBUTING.md)

这里提供独立的数值参考、预填充成本估算和本机 Chat 小型负载工具。
工具与服务安装分离，不启动、停止、安装或升级模型和服务。

## 离线核验

使用 Python 3.11 或更新版本。默认离线测试和数值参考需要 NumPy。在干净检出目录执行：

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy
.venv/bin/python -IB tools/gdn_chunked_ref.py
.venv/bin/python -IB tools/mrope_ref.py
.venv/bin/python -IB tools/roofline_prefill.py
.venv/bin/python -IB -m unittest discover -v -s tests
```

GDN 参考比较分块和顺序递推。MRoPE 示例核对图片、视频和文字的混合位置。
Roofline 报告采用历史假设估算，不进行硬件实测。测试使用合成输入和模拟传输，
无需引擎检出目录、GPU、模型或在线服务。

## 可选的 CPU 测试夹具生成

另用装有 NumPy、Pillow 和 Transformers 的 Python 环境。视频处理还需要 CPU 版
PyTorch 与 torchvision。已验证 Python 3.12、NumPy 2.5.2、Pillow 12.3.0、
Transformers 5.16.1、torch 2.14.0+cpu 和 torchvision 0.29.0+cpu。
`MODEL_DIR` 指向本地 Qwen3.8-Flash-Next 视频处理配置所在目录。工具仅读取这份
JSON，不加载权重。

```sh
python3 -IB tools/vision_processor_ref.py --output build/images
python3 -IB tools/video_processor_ref.py --config "$MODEL_DIR/video_preprocessor_config.json" --output build/videos
```

在模型目录外选新的输出目录，产物仅留本机。图像工具生成两对 PNG 和文本文件，
视频工具生成 27 张 PNG 及六例视频的 JSON 参考值。请为文件预留约 250 MiB。
这些夹具用于独立验证预处理。

## 本机 Chat 负载

限已授权的回环服务。共享 Thor 开发场景须在整个启动、请求和停止阶段持有
[引擎 GPU 租约](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/main/AGENTS.md)。
工具使用标准库发送真实请求，不重试生成。

```sh
python3 -IB tools/loadtest.py --port 8000 --model qwen3.8-flash-next \
  --concurrency 2 --requests 4 --max-tokens 32
```

报告统计生成令牌数与耗时。性能决策使用引擎的正式评估流程。

## 来源与接口

六个工具源自 [Qwen4-Thor 提交 c516bb6](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/c516bb6a975e5ba11d0ab74e58750048b2281da0/tools)，
沿用 [MIT 许可](LICENSE)，现由本仓独立维护。客户端只使用回环地址上的
`/v1/chat/completions` HTTP 接口。
