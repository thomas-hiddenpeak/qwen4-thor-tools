# Qwen4-Thor Tools

[English](README.md) · [引擎](https://github.com/thomas-hiddenpeak/qwen4-thor) · [贡献指南](CONTRIBUTING.md)

这里提供应用客户端、独立的数值参考、预填充成本估算和本机 Chat 小型负载工具。
工具与服务安装分离，不启动、停止、安装或升级模型和服务。

## Chat 和 Responses 客户端

仅用本仓即可重建与[引擎交接记录](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/5142a8df03fba5df7e3997da1a02a132a0acb1f6/docs/evidence/serve-response-cache-20261228/README.md)
相同的客户端归档。服务端可脱离这些应用客户端运行。请从可信、干净的 Git 检出开始，浅克隆也可使用。
在 Linux 上打包需要 Python 3.11 或更新版本、支持 `archive --mtime` 的 Git 和 GNU gzip。
无需引擎仓、模型、运行中的服务或已安装的 OpenAI SDK。

| 包 | 选择方式 | 文件数 | SHA-256 前缀 |
|---|---|---:|---|
| 单轮 Chat 与 Responses 读取器 | 默认 | 8 | `6577bd903d69` |
| Responses 工具续答和写入恢复 | `--tool-followup` | 10 | `a3163eb3eec0` |
| 以上两组加项目标题与引用校验 | `--project-title` | 16 | `9cda3453edf6` |

十文件包不含 Chat 辅助模块。已存 Chat 操作请选择默认包或十六文件包。
使用完整归档并保留原始相对路径。包内包含 Python 模块、Node ES 模块和 Responses 的
TypeScript 类型声明。接入实际 SDK 时参阅[客户端合同](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/5142a8df03fba5df7e3997da1a02a132a0acb1f6/docs/SDK_METHOD_COMPATIBILITY.md)。

```sh
python3 -IB tools/client_handoff.py --build
python3 -IB tools/client_handoff.py --tool-followup --build
python3 -IB tools/client_handoff.py --project-title --build
```

各命令输出 `build/clients/<sha256>/` 下的归档路径。将 `archive` 设为收到的归档文件，
`app` 设为新建的空目录。以下示例先核实默认包，解包后再逐件核对清单所列文件。
如果选择其他包，两次检查须使用相同的选择参数。操作时保持目录稳定，避免并发写入。

```sh
python3 -IB tools/client_handoff.py --check "$archive" &&
  tar -xzf "$archive" -C "$app" &&
  python3 -IB tools/client_handoff.py --check-files "$app"
```

[clients.json](clients.json) 记录完整摘要、上游源码提交和交付回执。
文件与[原始源码](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/d19bdabb869be1f67c48c84fb5efa25a18f8e591/tools)逐字节相同。
核验工具沿用[引擎打包逻辑](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/5142a8df03fba5df7e3997da1a02a132a0acb1f6/tools/ci/client_handoff.py)。
保留 [MIT 许可](LICENSE) 和源码中的 Unicode 声明。后续更新时成组替换匹配的源码和回执。
已有操作沿用签发包、原请求与断点。核验失败时，从该操作最初的引擎交接记录取回相同 SHA-256 的完整归档。
不能为修复安装而重发写入。

## 离线核验

使用 Python 3.11 或更新版本。默认离线测试和数值参考需要 NumPy。客户端测试另需 Git、gzip 和 Node.js（已测 24.18.0）。在干净检出目录执行：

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

## 英文 METEOR 评分参考

使用 Python 3.12 复现原始分数，只需标准库。请在本地准备
[NLTK WordNet 3.0 语料压缩包](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip)。
转换器先核验压缩包和生成的词表，再创建新文件。已有输出不会被覆盖。

```sh
python3 -IB tools/prepare_meteor_lexicon.py wordnet.zip meteor-3.0.zlib
echo '{"input":"blue car","reference":"blue auto","meteor_work_budget":285}' | python3 -IB tools/meteor_ref.py meteor-3.0.zlib
```

每行输入一个 JSON 对象，含换行最多 32 MiB。工作量预算为非负整数。
示例得分 0.9375，消耗 285 单位。预算不足时返回空分数，工作量为零。
离线工具没有服务沙箱，请只用于可信数据。本仓不分发语料和编译词表。
期望词表的 SHA-256 为 `fe649820402b5d695d52527419c0aafd378ecca06591b9cd3418ba3b2121ca9e`。

[原始评分器](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/f2d2870bc3143479ddaa8fda36825c1d8c7d4f69/src/server/eval_meteor.py)
及转换器源自 MIT 许可的引擎版本 `f2d2870bc`。命令行新增显式词表选择、
输入校验和排他创建。[NLTK 3.9.2 Porter 实现](https://github.com/nltk/nltk/blob/3.9.2/nltk/stem/porter.py)
保留默认扩展，移除了抽象基类和演示。详见 [Apache 2.0 许可](third_party/licenses/nltk-porter/LICENSE.txt)
和 [Princeton WordNet 条款](third_party/licenses/wordnet/LICENSE)。

## 来源与接口

首批六个工具源自 [Qwen4-Thor 提交 c516bb6](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/c516bb6a975e5ba11d0ab74e58750048b2281da0/tools)，
沿用 [MIT 许可](LICENSE)，现由本仓独立维护。负载工具只使用回环地址上的
`/v1/chat/completions` HTTP 接口。

## 重建正则表达式的 Unicode 数据

先在本地解压 [regex-syntax 0.8.8 归档](https://static.crates.io/crates/regex-syntax/regex-syntax-0.8.8.crate)。
此离线转换器只需 Python 3.11 以上的标准库，解析数据前校验 Unicode 16.0.0
输入和许可的固定摘要。工具不编译 Rust 包，也不覆盖已有输出。

~~~sh
python3 -IB tools/regex_unicode.py regex-syntax-0.8.8/src/unicode_tables unicode.inc
sha256sum unicode.inc
~~~

预期 SHA-256 为
`5b5e0fa5dcc2d7a10f50886af881731446da212e504a5beb3f621c97534fb881`。
输出包含属性别名、闭区间和简单大小写映射。再分发时请一并保留
[数据与源码声明](third_party/licenses/regex)。引擎直接使用主仓已提交的数据构建。
