# Qwen4-Thor Tools

[English](README.md) · [引擎](https://github.com/thomas-hiddenpeak/qwen4-thor) · [贡献指南](CONTRIBUTING.md)

这里提供独立的数值参考、预填充成本估算和本机 Chat 小型负载工具。
工具与服务安装分离，不启动、停止、安装或升级模型和服务。

## 离线核验

使用 Python 3.11 或更新版本。只有数值参考及其测试需要 NumPy。在干净检出目录执行：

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

四个工具源自 [Qwen4-Thor 提交 c516bb6](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/c516bb6a975e5ba11d0ab74e58750048b2281da0/tools)，
沿用 [MIT 许可](LICENSE)，现由本仓独立维护。客户端只使用回环地址上的
`/v1/chat/completions` HTTP 接口。
