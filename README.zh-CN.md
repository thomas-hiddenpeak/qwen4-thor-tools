# Qwen4-Thor Tools

[English](README.md) · [引擎](https://github.com/thomas-hiddenpeak/qwen4-thor) · [贡献指南](CONTRIBUTING.md)

独立客户端、数值参考和负载工具无需检出引擎。另有专供引擎开发者使用的验收源码。
部分历史流程可能启动模型、停止服务或修改设备状态。请先读[工作区说明](#引擎研发与验收)。

## 引擎研发与验收

下文独立客户端可直接使用。只有引擎研发、历史实验、v29 之前的可选兼容构建及发行验收
需要[引擎源码](https://github.com/thomas-hiddenpeak/qwen4-thor)。
[原公开版本](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/020d6b9b64521c2de5171b73578774c6e4e2c06f)
提供 [7,272 个原始路径](https://github.com/thomas-hiddenpeak/qwen4-thor-tools/blob/28d4da614860afe7bede705d4f6cb333391649c5/engine/sources.tsv)。清单用制表符分隔 Git 模式、对象 ID、
SHA-256、原路径、此仓路径。45 个完全相同的文件直接复用独立工具版本，10 个同名异版
文件在 `engine/` 分开保留。保留 MIT 许可及[上游声明](third_party/engine-notices)。

### 准备独立工作区

使用 Linux、Python 3.11 或更新版本和 Git。从剥离后的**原生引擎仓**根目录执行，选择全新的输出路径。
工具仓版本须与引擎工作流完全一致，较新版可能已改动。仅准备检出时需要网络，已有本地提交也可使用。
输出位于引擎检出目录内时，必须使用该检出目录内的 `.q4t-work/`。
外置临时盘可以使用自己的 `.q4t-work/` 目录。

```sh
pin=$(awk '/repository: thomas-hiddenpeak\/qwen4-thor-tools$/ {getline; print $2}' .github/workflows/change-checks.yml)
test "${#pin}" = 40 &&
  git clone --no-checkout https://github.com/thomas-hiddenpeak/qwen4-thor-tools.git .q4t-work/pinned-tools &&
  git -C .q4t-work/pinned-tools switch --detach "$pin" &&
  python3 -IB .q4t-work/pinned-tools/tools/engine_workspace.py --engine . --output .q4t-work/qa
```

最后一条命令离线核对两份工作流固定的提交、逐件内容与权限，只在本地 Git 树补入缺失文件，
遇到冲突停止。新工作区与引擎共用 Git 目录和 GPU 锁。为兼容读取 Git 对象的工具，
独立工作区使用本地临时提交，父提交才是实际引擎版本。不要发布临时提交、用于设备登记或直接在其中开发。
请在文件所属仓修改。准备程序不会安装、启动或替换服务。

```sh
git -C .q4t-work/qa rev-parse HEAD HEAD^
(cd .q4t-work/qa && python3 -IB tools/ci/serve_handoff.py --check)
```

活动任务及绑定路径的证据须保留工作区。仅在核对未跟踪、忽略的产物后，才能对可丢弃的干净工作区运行
`git worktree remove .q4t-work/qa`。历史证据、登记包、用户数据和长稳计划保持原位，
不要复制到工具仓。历史脚本可能依赖旧路径、修改服务、需要管理员权限或使用 GPU。
逐项查阅原操作规程和租约规则，禁止批量执行导入脚本。复现旧环境时按原签发记录选用引擎与工具仓版本。

在工具仓运行 `python3 -IB tools/engine_workspace.py --check` 可单独核对清单。
[当前清单](engine/sources.tsv)跟踪后续经评审的变动。将 `--check` 换成
`--check-origin --engine /path/to/engine`，还可对照首批迁移 `28d4da614`
和引擎原件。须在本地保有两仓的原始提交。单用客户端无需检出引擎。

### 核对 Qwen4-35B-A3B NVFP4 文本路径

使用 RadixArk 的 `b5e5f103d0413640b83981af5b9cb932fd0e6d53` 权重。
离线诊断使用支持 CPU float8 的 PyTorch、safetensors 和 tiktoken。
程序不导入模型目录的代码。引擎和已记录结果的复核程序均无需这些包。

新采样遵守[引擎 GPU 独占规则](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/main/AGENTS.md)。
在新的私有工作区中执行 `q4t_text_capture "$MODEL" "$CAPTURE"`。
在跟踪目录中为 `q4t generate "The capital of France is" --model-dir "$MODEL" --no-mtp --max-prefill 512 --max-tokens 2`
设置 `Q4T_MLP_DUMP=diag Q4T_MOE_DUMP=diag`。中间张量只保留在本机。

```bash
python3 -IB tools/qwen4_text_boundaries.py "$MODEL" "$CAPTURE" "$TRACE"
python3 -IB tools/qwen4_text_reference.py "$MODEL" --capture "$CAPTURE" --next
```

首条命令固定每层输入核对算子、路由与解码状态。第二条命令用 W4A4 专家在 CPU
独立递推。两者均针对短文本。第一批 Thor 候选的贪心 token 相同，
整链 logits 误差超过 15%，第二条命令非零退出。固定 FP32 累加顺序的新候选
必须在两步分别满足原 15% 上限。配套复核保留既有失败，核对新轨迹，
并用项目版本和合成对照检查工具回填结果。两条数值命令均未修改。
NVIDIA 权重载荷不同，不能互认这些结果。

在配套工作区通过 `tools/evalscope/run_acceptance.py` 运行单流 HTTP 矩阵时，
加 `--qwen4-35b` 并将权重根目录传给 `--model-dir`。客户端使用本地
`tokenizer-compat` 目录，检查请求和响应中的 `qwen4-35b-a3b` 服务名。
基线使用非投机解码、专家驻留。仅在配套的试验引擎上加 `--mtp --mtp-k 3`
测试单槽全量输出头。性能入口逐条核对响应 ID 和服务端接受次数直方图，
在 `mtp-activity.json` 记录结尾的普通解码词元数。
单独诊断时再加 `--mode performance --perf-lengths 1024 --perf-repeats 1
--mtp-phase-timing`，带计时的请求不计入速度对比。
对照使用同一模型生成的参考，默认配置和现有 Flash 参考不变。

精确检索的 11 个提示用本地分词器制备一次，双方用 `--fixtures` 复用同一目录。
重新编码跳过目标长度时，生成器依次从下一条完整填充记录开始，最多重试三次。
模板、插入深度、答案唯一性、服务端精确词元数和停止条件保持不变。

在[引擎 #1730](https://github.com/thomas-hiddenpeak/qwen4-thor/issues/1730) 的配套工作区
运行 `python3 -IB docs/evidence/qwen4-35b-perf-20261229/verify.py`，
离线复核保留的 HTTP、数值及 GPU 计时记录。复核不推断统计等价性，也不授予部署资格。

### 对照 Qwen4 35B 参考工作负载

复核 1 月 2 日的普通推理 16K 时间线时，运行
`python3 -IB tools/qwen4_ordinary_trace.py DIRECTORY`，目录指向引擎的
`docs/evidence/qwen4-35b-ordinary-flow-20270102`。本机如有两份原始
Nsight Systems 导出，可加 `--exports Q4T.sqlite VLLM.sqlite` 校验身份并
离线重建汇总。中间段的词表投影计入预填，`moe.union` 对专家活动取时间
区间并集。提供原始导出后再加 `--budget`，可获得首词窗口的 JSON 数据，
包括活动时长、六类投影内核的时间并集、其余活动及跨流空档。各区间只
描述实测的调度。将 `--budget` 换为 `--transfers`，可关联 124 次前缀
同步拷贝、四次 FP8 上传与相应的主机调用。空档包含 CUDA 以外的工作，
无法单独确定存储延迟。性能判定沿用原始无插桩 HTTP 数据。

复核 C8 时，运行 `python3 -IB tools/qwen4_ordinary_trace.py DIRECTORY
--expert-order`，目录改为 `docs/evidence/qwen4-35b-output-pack-20270102`。
默认核对公开时间线和专家汇总。如有两份原始 q4t 导出，再加
`--exports Q4T.sqlite C8.sqlite`，重建压缩输出投影和共享专家、路由专家的
启动顺序。每份轨迹取最后 225 个解码步，每步 40 层。报告中的跨度从
联合投影开始计到最终合并结束，包含并发工作。

区分重叠时段时，运行 `python3 -IB tools/qwen4_ordinary_trace.py DIRECTORY
--exclusive`，目录指向 `docs/evidence/qwen4-35b-terminal-20270102`，
保留上文两份时间线的相邻目录。报告检查首个窗口和最后 225 个解码步。
同时活动的类别用加号连接，每个时段只计一次。加
`--exports Q4T.sqlite VLLM.sqlite` 或 `--exports Q4T.sqlite C8.sqlite`
可从相应两份原始导出重算，第三份仍按公开时间线核对。
仅凭各时段的长度无法预测加速幅度。

测量无投机参考时，在同一引擎独占 GPU 租约内启动关闭投机的新 vLLM
回环实例并运行
`python3 -IB tools/qwen4_plain_reference.py RESULTS plain.json --port PORT`。
另存实际生效的引擎配置与退出记录。该客户端复用下方原始请求，
包括 256 个输出词元及忽略 EOS 的设置。在生成前核对全部输入 ID，
每次要求只完成一条请求，拒绝前缀命中和草稿活动，不保存提示和生成正文。
先与 q4t 普通解码比较，历史 MTP3 单列，并报告两套系统的专家计算精度。

在本仓库运行 `python3 -IB tools/qwen4_reference_speed.py RESULTS summary.json`，
读取本地 vLLM 的 `samples_qwen4_mtp3_kv6_qwen4-chat-v1_{1024,4096,16384}.jsonl`。
每档先核对两次预热和三条各不相同的实测输入。报告包含流中首个和末个非空内容
的时间、解码速度和总时间，不保留提示或生成正文。请使用新的输出文件。

加上 `--frame-timing` 可按秒记录第二个非空输出到达时间、前两个非空输出
的间隔，以及相邻非空输出的最大间隔。每档先逐请求计算，再对预热后的各项
读数分别取中位数。一个分块可能包含多个词元。此选项适用于 vLLM 留存数据和
q4t 实机响应。省略时保持原报告格式。请同时保存服务端投机设置和接受记录。

实机回放需在安装 Python `tokenizers` 的环境加上
`--port PORT --tokenizer MODEL/tokenizer-compat/tokenizer.json`。在同一个引擎
GPU 租约中启动新的本机回环 q4t，单槽、预填 4096、上下文 17664、关闭 MTP。
预检须用消息或已渲染提示完整复现原词元 ID。提前停止不能通过 256 词元对照。
另查服务端缓存和退出记录。vLLM 启用了 MTP 并忽略 EOS。

在配套引擎工作区用 `python3 -IB docs/evidence/qwen4-35b-speed-20261230/verify.py`
离线核对[有序候选](https://github.com/thomas-hiddenpeak/qwen4-thor/issues/1732)。
五档验收和参考速度对照独立判定。

后续超连接与单行投影变更在对应的配套工作区中执行
`python3 -IB docs/evidence/qwen4-35b-hc-20261230/verify.py`。
核对两轮先导、数值捕获、逐档比较及原始 15 条自然文本的输出摘要。
原有 61 项主机合同和 3 项跳过的 Flash 文件检查分别核对。

后续无投机对照在相应的配套工作区运行
`python3 -IB docs/evidence/qwen4-35b-staging-20261230/verify.py`。
分别检查独立与组合先导、稀疏注意力差分、整模型对照和五档未通过的原因。
复核成功表示原有判定可重现。已验收引擎与无投机 vLLM 另作比较。

超连接注入八行并行实验在配套工作区运行
`python3 -IB docs/evidence/qwen4-35b-inject-20261230/verify.py`。
逐档单独检查首次未命中缓存的请求、普通解码、有序运算、检索、内存和清理。
与上一版 q4t 逐条核对输入输出，按首词、解码和整段耗时与关闭投机的
vLLM 比较。离线复核只读取已有记录，无需 GPU。
按五份服务日志摘要核对每次启动时请求和生效的无投机模式。
先导要求 1K 解码中位不回退，4K 至少提高 2%。正式五档要求每档
解码中位至少提高 2%。

单词元 GDN 输入投影在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-gdnrow-20261230/verify.py`。
离线复核 18 组投影、45 份捕获、CPU 对照、检索、内存和实际生效的无投机模式。
先导与五档各档解码中位较超连接注入版的增幅均超过 2%。
200K 首条整段变慢，实验在自然文本前停止。复核成功表示重现了
NO_GO 判定。首词变化单列供工程评审。

窄投影预填分块与单行联合投影使用配套引擎记录，在合成工作区执行
`python3 -IB docs/evidence/qwen4-35b-joint-20261230/verify.py`。
对照已验收的超连接注入版，分别核对首条与中位整段时间，要求每档解码中位
至少提高 5%，复核全部 23 组投影。与同机无投机 vLLM 的比较单列。

单词元路由与共享专家投影在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-moein-20261230/verify.py`。
以上述联合投影版为父版。单词元实验要求每档解码中位至少提高 2%，
首条与中位整段均缩短，24 组投影检查全部通过。首词变化单独评审，
包括前缀命中。44K 和 200K 的首条整段都变慢，成功复核必须重现这两处
未达标和 NO_GO 判定。已在自然文本前停止，未新增 vLLM 对照。

异步预填与单词元 MoE 组合实验在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-overlap-20261230/verify.py`。
先复核异步预填单项停损。仅组合版进入 27 组投影、检索和五档测试。
逐档核对未命中首词、首条及中位整段时间，要求每档解码中位至少提高
5%，并核对服务实际关闭了 MTP。44K 首条的首词和整段均变慢。
成功复核必须重现停损，并拒绝停损后追加的自然文本测试。

共享前缀保存、超连接和全词表三项先导在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-writecheck-20261231/verify.py`。
逐项核对请求和生效的 MTP 设置，每份程序对应各自的父版请求，分别报告
判定。区分逻辑写入量和文件累计占用。缓存写入缩短不能代替解码达标。
三个实验都使用普通生成。

GDN 与常驻专家预填实验在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-arena-20261231/verify.py`。
前两版停在先导。第三版复用当时空闲的专家工作区并通过数值检查。
按档分开复核未命中首词和缓存复用，逐阶段与原基线对照 CUDA 申请峰值。
可选的 `--emit-probes ENGINE_ROOT` 从实测 Git 提交重建两份数值检查源码，
仅写入新建的 `.q4t-work/arena-probes`，不会启动模型或使用 GPU。

35B 普通推理组合在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-balance-20261231/verify.py`。
逐档复核未命中首词、解码速度和整段时间，另查 44K 共享前缀保存、
校验与取消测试、MTP 实际状态和设备租约。前序全部达标后才核对自然
输入，对照使用单独核验的无投机 vLLM 记录。本地 Git 有实测提交时，
可加 `--emit-probes ENGINE_ROOT` 在新建的 `.q4t-work/balance-probes`
中重建六份诊断源码。缓存套件覆盖写前失败，另一个 CPU 探针用真实
直接 I/O 核对部分写入的返回值。两种操作均不使用 GPU。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-kv-stride-20261231/verify.py`，
可离线复核 35B 普通推理的 KV 分段写入。分别核对冷请求与缓存命中的
耗时、写入字节范围、恢复结果和输出一致性，无需加载模型。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-channel-slab-20261231/verify.py`，
可复核 35B 预填展开 32 通道的六条 HTTP 响应和未采用的原因。
有原始对照、候选程序和 CUDA 工具时可加 `--inspect CONTROL CANDIDATE`
复核生成的指令。两项检查均不运行推理。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-qsa-heads-20261231/verify.py`，
可离线复核八头稀疏注意力先导的全部输出坐标、普通解码和冷请求耗时
门槛及八头、十二头内核的指令报告。有两份原始程序和 CUDA 工具时，
可加 `--inspect CONTROL CANDIDATE` 重新生成报告，无需运行推理。

追踪单条 35B 请求时，在配套工作区通过引擎的 GPU 独占守卫执行
`tools/evalscope/profile_http.py`。传入 `--qwen4-35b --lengths 4096`、
原始 `--accepted-run`、`--binary`、`--model-dir`、空闲的回环 `--port`
和 `.q4t-work/` 下全新的 `--output`。仅使用可信的本机五档记录及原程序。
该选项要求单槽、预填 8192、长度 208896、原分词器、关闭全部投机。
默认 Flash 回放仍单独处理。Nsight Systems 只用于开发，原始追踪文件
保留在本机。对外速度使用未插桩实测。
在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-decode-timeline-20261231/verify.py`，
核对原始请求、GPU 独占记录和 255 步普通解码。持有原始私有导出时，
附加 `--trace PATH/trace.sqlite` 可逐步复算并检查显存申请与空档的重合。
仅凭重合时长无法确定优化收益。

后续 35B 单词元工作区试验在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-row-scratch-20261231/verify.py`。
分别核对初版释放失败、修复版先导和组合版 44K 未通过的记录。
有包含研究提交的可信本地引擎仓时，附加 `--check-sources ENGINE_ROOT`。
可再加 `--ownership ENGINE_ROOT/.q4t-work/owner-check`，用 g++-14
和主机替身在全新目录编译两版的释放路径。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-save-latency-20261231/verify.py`，
可复核已通过五档的 35B 程序首次保存前缀的耗时。离线检查原始 HTTP
身份、摘要与写入重叠时间，按采样区间两端分别估算工作进程停留在
`pwrite` 的时间。另核对未通过的 44K 分段写入先导中所有字节和两段耗时。
在包含研究提交的可信仓库上，附加 `--check-sources ENGINE_ROOT` 核对源码差异。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-rect-tile-20261231/verify.py`，
可离线复核 35B 每线程 8 行 16 列预填的 HTTP 结论、分块索引、寄存器数和两种写回路径。
附加 `--check-sources ENGINE_ROOT` 核对保留的 Git 版本，或附加
`--inspect CONTROL CANDIDATE` 用 cuobjdump 复核两份原始程序。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-norm-read-20261231/verify.py`，
可离线复核单词元归一化实验。核对范围包括关闭 MTP 的普通解码、变慢的 4K 首条
请求和两个内核的加载顺序。附加 `--check-sources ENGINE_ROOT` 核对保留的 Git 版本，
或附加 `--inspect CONTROL CANDIDATE` 用 cuobjdump 检查两份原始程序。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-prefix-groups-20261231/verify.py`，
可离线复核共享前缀合写实验。脚本重算关闭 MTP 的 HTTP 结论、还原带填充的写入
边界，并分列两个主机夹具中工作进程的写入耗时和线程 CPU 时间。
附加 `--check-sources ENGINE_ROOT` 核对保留的研究提交。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-prefix-waves-20261231/verify.py`，
可离线复核已完成层的前缀转存。脚本区分首块预填和续算，核对 12 条普通 HTTP
结果并保留两次 44K 未通过的判定。附加 `--check-sources ENGINE_ROOT` 核对源码
时，本地引擎仓还需包含 `main`、`codex/35b-prefix-waves`、
`codex/35b-norm-read` 和 `codex/35b-row-scratch` 的提交历史。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-prefix-area-20261231/verify.py`，
可复核两版普通 HTTP 先导和三种通道宽度的 16 组投影用例。两版在关闭
MTP 时均未达标，仅首版另有整模型捕获。附加 `--check-sources ENGINE_ROOT`
需要本地有 `codex/35b-prefix-area` 的历史。保留程序和 CUDA cuobjdump 时，
可用 `--programs DIR` 核对已链接的内核。离线核对无需 GPU 和权重。

配套工作区的 `tools/evalscope/run_acceptance.py` 默认预填上限为 8192。
对 35B 无投机性能或质量验收，可加 `--qwen4-35b --max-prefill 4096`
覆盖较小的工作区。4096 档在发送请求前要求唯一的服务容量报告，
请求值与实际值必须一致，且内存预算检查通过。
只用容量与客户端调度相同的记录比较速度。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-repair-reuse-20270101/verify.py`，
复核 35B 普通 HTTP 先导、停止晋级的判定和 48 组 BF16 差分。
16K 软件追踪来自上一个研究版，只用于定位耗时。离线复核无需 GPU。
可加 `--check-sources ENGINE_ROOT` 对照研究提交。在原机加
`--programs DIR` 核对日志、程序、CUDA 13.3 cuobjdump 结果、权重记录与追踪导出。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-prefill-handoff-20270101/verify.py`，
复核两次 35B 预填试验的共享内存布局、独立差分、两组 HTTP 先导，
以及后续关闭 MTP 的质量和五档结果。冷首词与缓存命中分别核对。
离线回放无需模型。保留研究提交时可加 `--check-sources ENGINE_ROOT`。
在原机使用 `--programs DIR` 时还需保留程序、日志、权重核验记录、
未变更的分片和 CUDA 13.3 cuobjdump。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-hc-prefetch-20270101/verify.py`，
复核超连接权重读取的两轮试验。分别检查单行版本和组合预填版本的
无 MTP 运行记录、CPU 对照、11 题检索和五档 HTTP。保留两轮研究历史时
加 `--check-sources ENGINE_ROOT`。可选的 `--programs DIR` 使用
CUDA 13.3 cuobjdump，核对本机程序、驱动修正、捕获和日志，还需要原有
八份启动记录、分片核对单及未变更的本机模型文件。默认回放核对
RadixArk 历史版本及 45 份捕获，无需访问权重。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-strict-cost-20270101/verify.py`，
复核 16K 严格投影分解、普通解码和独立超连接上投影试验，保留未过的解码和
4K 整段中位门槛及短探针的监控限制。保留研究历史时加
`--check-sources ENGINE_ROOT`。可选的 `--programs DIR` 还需要本机程序、
日志、CUDA 13.3 cuobjdump 和保留的 Nsight Systems SQLite 导出。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-repair-rows-20270101/verify.py`，
复核 35B 重算队列的三组无投机 HTTP 对照和 45 组用例，区分逻辑读取和物理流量。
候选未达到先导要求。保留研究提交时可用 `--check-sources ENGINE_ROOT`，
保留本机完整研究目录和 CUDA 13.3 cuobjdump 时可用 `--programs DIR`。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-operand-order-20270101/verify.py`，
复核 35B 有序投影试验。比对六条普通请求与实测对照，包括缓存等待和流式字节分词序号，
另查静态操作数复用。复核成功表示候选按原门槛停止。
保留研究提交时可用 `--check-sources ENGINE_ROOT`，保留原程序和 CUDA 13.3
cuobjdump 时可用 `--programs DIR`。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-ordered-prefix-20270101/verify.py`，
复核 35B 的无投机解码、CPU 对照、11 项检索、五档 HTTP 和 490 个提前写入的 KV 块。
对齐后实写量、逻辑计费及整段耗时分别检查。保留实测与修正提交时可用
`--check-sources ENGINE_ROOT`。使用 `--programs DIR` 逐字节核对两份本机程序，
仅允许协议摘要和 GNU 构建标识发生变化。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-screen-outputs-20270101/verify.py`，
复核 35B 输出投影的两组无投机对照、停损判断、40 组差分和一次 4K 请求的
150 个矩阵。四列和七列批数来自相同掩码，本轮仅对七列方案计时。
相对前次研究的增益未达标，诊断后停止。保留研究提交时可用
`--check-sources ENGINE_ROOT`，本机程序用 `--programs DIR` 核对。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-screen-inputs-20270101/verify.py`，
复核 35B 无投机预填的注意力查询与门控、共享专家输入投影试验。
严格版和前一研究版分别比较。检查新增矩阵宽度、30 组投影差分、一条 4K
请求的 110 个矩阵、模型输出、检索答案和 HTTP 耗时门槛。分别对比前版和
同一无投机 vLLM 的首词、每词解码时间及整段延迟。这些样本无法证明
任意输入等价。保留研究历史时可加 `--check-sources ENGINE_ROOT`，
本机留存程序用 `--programs DIR` 核对。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-gdn-panels-20270101/verify.py`，
复核 35B 无投机 GDN 调度试验。两档冷首词增益均未达到 2%，首条整段均变慢。
仅前序诊断的末次采样仍含本次 GPU 上下文。正式先导和投影探针均要求首尾空闲。
保留研究历史时可加 `--check-sources ENGINE_ROOT`，本机留存程序和轨迹用
`--programs DIR` 复核。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-bf16-prefix-20270101/verify.py`，
复核 35B 无损存储试验，分别核对实际写入量和逻辑计费。
检查原文回退、损坏拒绝、普通 HTTP 延迟、质量与原 44K 保存上限。
保留研究历史时可加 `--check-sources ENGINE_ROOT`，本机留存文件用
`--programs DIR` 核对。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-first-prefix-20270101/verify.py`，
复核首块分层读回、缓存短写故障、无投机 HTTP 计时和单独的 4K 严格对照。
该样本不能证明其他输入等价。保留研究历史时可加 `--check-sources ENGINE_ROOT`，
本机保留的程序用 `--programs DIR` 核对。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-pair-feed-20270101/verify.py`，
复核无投机 HTTP 计时和单独的 4K 严格对照，覆盖 60 个 GDN 投影。
该样本不能证明其他输入等价。保留研究历史时可加 `--check-sources ENGINE_ROOT`，
本机保留的程序用 `--programs DIR` 核对。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-conv-window-20270101/verify.py`，
复核普通预填的八行卷积，包括输入历史、尾块、状态、HTTP 计时及资源限制。
保留卷积、超连接与 GDN 研究历史时可加 `--check-sources ENGINE_ROOT`。
本机保留的程序用 `--programs DIR` 核对。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-hc-feed-20270101/verify.py`，
复核普通单行超连接和组合 30 层 GDN 布局的两次独立先导。
请求模式或实际服务模式任一开启投机时拒绝通过。保留
`codex/35b-hc-feed` 和 `codex/35b-decode-capacity` 历史时可加
`--check-sources ENGINE_ROOT`。本机保留的程序用 `--programs DIR` 核对。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-gdn-pair-20270101/verify.py`，
复核无投机 QKV/Z 先导和两项有序投影对照。保留 4K 两项未过和全部缓存等待。
有限样本不能证明普遍数值等价。有 `codex/35b-gdn-pair-screen`
和 `codex/35b-decode-capacity` 历史时可加 `--check-sources ENGINE_ROOT`，
本机程序用 `--programs DIR` 核对。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-known-rows-20270101/verify.py`，
复核无投机 GDN 研究的提示边界、实机差分、检索、200K 索引提前保存及五档 HTTP。
保留 `codex/35b-gdn-known-rows` 与 `codex/35b-decode-capacity` 历史时，
可加 `--check-sources ENGINE_ROOT`。有本机保留产物时可加 `--programs DIR`。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-compact-rows-20261231/verify.py`，
可复核紧凑布局的预填先导、六条整段耗时与 1K 冷首词未达标项。
200K 提前写入块数仅为推算。有 `codex/35b-compact-rows` 与
`codex/35b-decode-capacity` 历史时可加 `--check-sources ENGINE_ROOT`，
有实测程序时可加 `--programs DIR`。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-view-capacity-20261231/verify.py`，
可离线复核 16、26、30 层 GDN 对照。保留 `codex/35b-decode-capacity`
历史时可加 `--check-sources ENGINE_ROOT`，持有实测程序时可加
`--programs DIR`。工具分别复核短先导和五档对照，检查 4096 词元分块
的前缀边界、保存字节数及两次长上下文恢复，无需加载模型。

在组合工作区执行
`python3 -IB docs/evidence/qwen4-35b-wide-repair-20261231/verify.py`，
可复核 35B 预填先导和停止决定。工具用每组入选坐标的实测数量比较两种
重算分块，仅统计逻辑读取量。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-read-deadline-20261231/verify.py`，
可用已保存的主机观测复核原超时误报及修复后的存储合同。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-read-overlap-20261231/verify.py`，
可复核 35B 普通推理的注意力和共享 KV 读取。回放分别核对 200K 先导、
同序五档、两次命中、冷请求和主机故障注入。保留候选历史时可加
`--check-sources ENGINE_ROOT`，持有实测程序时可加 `--programs DIR`。
离线回放无需 GPU 和权重。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-restore-waits-20261231/verify.py`，
可复核 44K 和 200K 主机恢复计时，逐块匹配直接读取与外层缓存调用。
夹具写入主机缓冲区，不能据此推断 GPU 传输耗时。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-qsa-order-20261231/verify.py`，
可复核 35B 普通推理注意力试验，包括首版冷首词未通过、诊断驱动失败
和两次前缀恢复变慢后触发的 200K 停止条件。
持有原始 Nsight 导出时，可用 `--trace SQLITE` 重建时间线。
用 `--check-sources ENGINE_ROOT` 和 `--programs DIR` 核对保留的提交与程序。
这些离线检查无需 GPU 和权重。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-split-mask-20261231/verify.py`，
可复核 35B 两版普通投影的 HTTP 先导、16 组差分、诊断统计与 44K 停止条件。
追加 `--check-sources ENGINE_ROOT` 核对两次研究提交。持有本地原程序时
可用 `--programs DIR` 核对身份，并比较严格版重建前后的可加载段。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-row-pair-20261231/verify.py`，
可复核 35B 在原缓存路径上的普通单词元与索引组合。追加
`--check-sources ENGINE_ROOT` 可对照引擎报告中的组合、归一化和短索引提交。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-prefix-panel-20261231/verify.py`，
可复核 35B 普通预填共用权重切片的 HTTP 结果、算子差分与逻辑读取量，
包括尾块与两组重算批次不齐的情况。可选的 `--check-sources ENGINE_ROOT`
需要本地有 `codex/35b-prefix-panel` 的提交历史。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-prefix-slot-20261231/verify.py`，
可复核 35B 隔离前缀传输试验的实际写入量、主机隔离用例与普通 44K 的
拒绝结论。另加 `--check-sources ENGINE_ROOT` 需要本地有
`codex/35b-prefix-slot` 和下述有效行试验的对照历史。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-live-keys-20261231/verify.py`，
可离线复核 35B 共享前缀快照、数值与检索结果及关闭投机的五档 HTTP。
44K 保存时间超限，复核会重现原判定。另加 `--check-sources ENGINE_ROOT`
可核对源码，需要本地有 `codex/35b-live-keys` 和对照的历史。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-prefix-waits-20261231/verify.py`，
可离线复核 35B 前缀工作进程的四轮主机记录，覆盖首次写入与同位置覆盖的
全部 564 次调用、摘要和恢复结果及同期磁盘活动。整盘计数无法识别每次
I/O 的发起者。复核无需 GPU、权重或重新探测磁盘。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-short-index-20261231/verify.py`，
可核对 35B 短上下文索引的全选和稀疏边界、四头映射及含首次前缀保存的
普通 HTTP 判定。可选的 `--check-sources ENGINE_ROOT` 需要本地引擎仓有
`codex/35b-short-index` 的历史。CPU 映射核对不能单独证明 GPU 分数正确。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-forward-timing-20261231/verify.py`，
可复核前向计算中断时 CUDA 计时事件的释放。脚本离线核对主机故障注入
和一次 Thor 普通 HTTP 请求的诊断记录，不使用 GPU。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-gdn-shadow-20261231/verify.py`，
可复核 35B 普通解码 GDN 输入副本的工作区上限、BF16 无损编码、累加
顺序、单槽复用与关闭投机的 HTTP 结果。本地保留实测 Git 提交时，
可加 `--check-sources ENGINE_ROOT` 重建实测的对照和捕获探针源码。
两种命令均不加载模型。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-vocab-planes-20261231/verify.py`，
可复核 35B 完整词表投影中的压缩与原始分组地址、通道顺序、实际解码模式、
HTTP 判定和指令记录。保留实测提交时可加 `--check-sources ENGINE_ROOT`。
有 CUDA 13.3 和 `DIR/{burst,vocabplanes}-program/q4t` 两个实测程序时，
可加 `--programs DIR` 重新反汇编。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-gdn-stripe-20261231/verify.py`，
可复核 35B GDN 的 QKV 与 Z 八行映射、有序递推和关闭投机的六条 HTTP 请求。
保留两份研究提交时用 `--check-sources ENGINE_ROOT` 核对源码。
有 CUDA 13.3 和实测程序 `DIR/gdnstripe-program/q4t` 时用
`--programs DIR` 核对内核。1K 有两项未达标。

在配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-hc-split-20261231/verify.py`，
可复核 35B 有序超连接的下投影与注入写入范围、共享操作数、普通
HTTP 门槛和两条计时样本。保留研究提交时可加
`--check-sources ENGINE_ROOT`。有 `DIR/hcsplit-program/q4t`
和 CUDA 13.3 时可加 `--programs DIR` 核对内核编译资源。

在 35B GDN 列映射试验的配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-gdn-xor-20261231/verify.py`，
可复核归并顺序、修正量来源、状态映射和普通 HTTP 结果。保留研究提交时
可加 `--check-sources ENGINE_ROOT` 核对源码。保留 `burst-program`、
`gdnscan-program` 和 `gdnxor-program` 目录时可加 `--programs DIR`
重新反汇编。

在 35B 重算共享操作数试验的配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-prefix-plane-20261231/verify.py`，
可复核普通 HTTP 先导与九组算子。共享内存字节数和屏障次数按重算循环
的源码推算，不能代表实测硬件流量。保留研究提交时可加
`--check-sources ENGINE_ROOT`，保留 `peakplane-program` 子目录时可加
`--programs DIR`。

在 35B 单行超连接预取试验的配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-hc-stage-20261231/verify.py`，
可分别复算分段计时和关闭投机的 HTTP 结论。保留研究提交时可加
`--check-sources ENGINE_ROOT`，有 `cuobjdump` 及 `burst-program` 和
`hcstage-program` 两个子目录时可加 `--programs DIR`，无需 GPU。

在 35B 重算队列试验的配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-prefix-queue-20261231/verify.py`，
可复核原版 1K 输出失败、修复版 HTTP 先导、三次独占租约和九组算子。
逻辑扫描次数按逐块选中量复算。保留两个研究提交时可加
`--check-sources ENGINE_ROOT`，保留 `peakqueue-program` 和
`peakfixed-program` 两个子目录时可加 `--programs DIR`，无需 GPU。

在 35B 部分和峰值试验的配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-prefix-peak-20261231/verify.py`，
可复核两次租约、HTTP 裁决、九组算子用例、有序抵消的舍入边界和短模型捕获。
保留研究提交时可加 `--check-sources ENGINE_ROOT`，也可用 `--programs DIR`
核对 `DIR/peakguard-program` 内三份程序的摘要。有限用例通过不能证明一般等价。

在 35B 超连接下投影与 GDN 还原试验的配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-gdn-mix-20261231/verify.py`，
可复核普通 HTTP、租约、计算块覆盖及 128 至 8192 行的工作区间隔。
保留各研究提交时可加 `--check-sources ENGINE_ROOT`，有 CUDA 13.3
的 `cuobjdump` 和 `DIR/gdnmix-program/q4t` 时可加 `--programs DIR`。
离线检查不能证明计算块实际重叠或数值等价。

在 35B GDN 预填直接读取试验的配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-gdn-direct-20261231/verify.py`，
可复核六对普通 HTTP 请求、资源记账和裁决，并在 CPU 上重建分块索引。
有三份研究提交时可追加 `--check-sources ENGINE_ROOT`。有 CUDA 13.3
的 `cuobjdump` 和 `DIR/gdndirect-program/q4t` 时，可追加 `--programs DIR`
核对静态代码。这一步不执行 GPU 内核，不能代替数值验收。

在 GDN 递推试验的配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-gdn-scan-20261231/verify.py`，
可复核两档 HTTP 未命中首词、解码、整段耗时、租约和原存储统计。
有两次研究提交时可加 `--check-sources ENGINE_ROOT`。
另有 CUDA 13.3 的 `cuobjdump` 和保留程序时，传入 `--programs DIR`
可核对循环指令。目录中需有 `gdn-scan-parent/q4t`、
`gdnstore-program/q4t` 和 `gdnscan-program/q4t`。
静态指令数不能代替实测耗时。

在 35B 无投机 GDN 存储试验的配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-gdn-store-20261231/verify.py`，
可将逻辑字节数与启动记录对账，复核 GPU 租约、六条 HTTP 响应和耗时、
吞吐门槛。加 `--check-sources ENGINE_ROOT` 可核对研究提交
`43629986280aa292c0fbd36a04c826ee57f66dd6` 相对父版的改动。
另有 NumPy 和本机原始 RadixArk 权重时，加 `--model-dir DIR` 可在 CPU 上
只读重算 BF16 分组统计。该复算只检查布局计数，数值等价性需另外验证。

在 35B 普通推理路由与激活打包试验的配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-route-pack-20261231/verify.py`，
可离线核对 HTTP 先导、实际模式、缓存、GPU 租约和每档裁决。
加上 `--check-sources ENGINE_ROOT` 可比较研究提交
`7445329774d1485084c82d2becf260147571978b` 和原始提交。

在 35B 四行预填试验的配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-quadstage-20261231/verify.py`，
可核对两轮先导均关闭投机、逐条比较 HTTP 请求和严格对照，并复算两次
未通过的原因。本地有研究分支时，加上 `--check-sources ENGINE_ROOT`
可核对投影源码。保留了三份程序且具备 CUDA `cuobjdump` 时，加上
`--programs DIRECTORY` 可核对
`DIRECTORY/{burst,regquad,asyncquad}-program/q4t` 的内核指令和资源。
全部检查均离线执行。

在 35B 前缀校验试验的配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-prefix-burst-20261231/verify.py`，
可离线复核严格程序在两种请求顺序中的缓存进程采样、未命中时的首词延迟、
关闭投机的 HTTP 结果和预设门槛。加上 `--check-sources ENGINE_ROOT`
可核对诊断源码，本地需有引擎提交
`66a04789c0442a8994dd20195a5697b114c0dcff` 和严格对照提交。

在普通推理分层保存试验的配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-layer-save-20261231/verify.py`，
可复核两轮 HTTP 先导、尾部八层提交前复制的状态、主机取消与恢复记录、
数值结果和完整五档判定。保存耗时包含等待尾层的时间。
加上 `--check-sources ENGINE_ROOT` 可核对诊断源码。本地需有引擎提交
`b44e19f92d60574ca99e730f0267a32d1eb3743e` 和严格对照。两种检查均离线执行。

在投影写回研究的配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-projection-store-20261231/verify.py`，
可离线比较普通推理与历史对照、同一 GPU 租约内第二次启动的对照。
首词时间包含保存缓存的全部耗时。加上 `--check-sources ENGINE_ROOT`
可从引擎 Git 历史核对诊断源码。本地需有实测研究提交
`b132887a8951547f133b8780146bb686c13735cb` 和严格基线。

多行有序预填研究在相应的配套工作区执行
`python3 -IB docs/evidence/qwen4-35b-quad-20261230/verify.py`。
复核提前读取停损、连续四值读取、直接数值对照和原有 61 项主机合同。
按档区分首次完整预填和后续缓存命中。分别报告对父版的改善和同机
vLLM 的达标情况。

配套的 35B MTP3 性能入口逐请求核对。若流式请求在投机前已提交一个普通
主模型词元，提交后的位置必须等于提示长度加一，并由最终直方图确认。
开启分段计时时，每轮记录还必须出现在这两个标记之间。
仅此时记录 `plain_lead` 和 `lead_position`。`plain_tail` 仍只统计最后
一至四个词元。

### 核对 Flash NVFP4 兼容性

在[引擎 #1719](https://github.com/thomas-hiddenpeak/qwen4-thor/issues/1719) 的配套工作区运行
`python3 -IB docs/evidence/flash-nvfp4-20261229/verify.py`。
离线核对两种权重布局的 CPU 用例、Thor 租约、普通解码与投机解码、工具回填、
流式终态和资源释放记录。核对时无需 GPU 或模型文件。

### 核对模型迁移与故障恢复

在[引擎 #1723](https://github.com/thomas-hiddenpeak/qwen4-thor/issues/1723) 的配套工作区运行
`python3 -IB docs/evidence/managed-model-binding-20261229/verify.py`。
离线从逐文件摘要复算模型身份，核对迁出和迁回时的两个程序版本与恢复账本，
再检查 Thor 租约及隔离实例模型故障前后的 Chat 回答。此检查不核准位置，也不登记发行包。

为新的 Live 验收准备输入时，将原生预检记录通过 `measured_model` 传给
`tools.serve_live.profile_acceptance.prepare_profiles`。夹具核对所选目录、
元数据和本机文件身份。原生封包工具仍须复核整个检查点。旧版验收保留旁路文件检查。

在配套引擎修订中运行
`python3 -IB docs/evidence/nvfp4-managed-20261229/verify.py` 核对标准
NVFP4 双包证据。独立的 `docs/evidence/nvfp4-device-20261229/verify.py`
还需后续设备回执。两者都只复核脱敏记录，不能授权发包或证明当前运行状态。

### 核对 CPU 合同构建

在配套工作区使用 CMake 3.25 或更新版本运行
`python3 -B -m unittest tools.serve_protocol.test_build_probe`。
检查覆盖脚本与工程两种生成方式、METEOR 编译选项和被改动测试词表的拒绝行为。
改动 `cmake/ChatProtocolIdentity.cmake` 时，引擎的变更选择器会自动运行此项。
用 `python3 -IB docs/evidence/serve-cpu-contract-20261228/verify.py`
核对[引擎 #1710](https://github.com/thomas-hiddenpeak/qwen4-thor/issues/1710)
的 CPU 原始结果。两条命令均不加载模型。

### 跨仓核对发行输入

使用干净可信、包含固定版本历史的工具仓和完整引擎仓。从工具仓根目录执行，
`engine` 指向实际引擎根目录。`base` 和 `candidate` 分别为真实引擎基线与候选的完整提交 ID。
基线必须是候选的祖先。不能使用临时验收提交。

```sh
python3 -IB tools/engine_evidence.py --engine "$engine" \
  --since-commit "$base" --source-commit "$candidate" --discover-receipts --impact
```

读取器离线比较 Git 对象，不运行历史验证器。`source_commit` 与各回执的 `commit`
保留真实引擎版本。`tools_by_engine_commit` 逐项记录对应工具版本，分离前为 `null`。
`reader_revision` 标识读取器版本。迁移前后的内容与模式均一致才视为未变。
两份工作流的固定版本须一致。缺少历史时先取回相应版本，输入吻合本身不能证明验收通过或授权部署。

## 写入失联后先核对

先停自动重试和跳转，在本地保留原账户、请求、资源 ID、操作键、父对象、选择器和断点。
查询时只用**路径模板**，不要传凭据或真实 ID。用 Python 3.11 或更高版本运行
[recovery.py](tools/recovery.py)，只需同目录的[三份公开合同表](tools/recovery_index)，
无需网络、SDK 或 Git。

```bash
python3 -ISB tools/recovery.py --summary
python3 -ISB tools/recovery.py --method DELETE --path '/responses/{response_id}?beta=true' --sdk node-6.34.0
python3 -ISB tools/recovery.py --method POST --path '/v1/evals/{eval_id}/runs/{run_id}/cancel' --sdk python-2.8.1
```

按 `--summary` 中的完整版本查询。仅 HTTP 方法大小写和开头的 `/v1` 可变。
`--guide` 列出 120 个首次发送组合，`--dump` 包含所有 1,434 行，也保留没有观测的项。
三份表沿用 [rev794 声明、恢复与错误索引](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/f43b9b1432edb6f5e5a5962078ab4ccb4593d7bd/docs/evidence/serve-loss-read-index-20261222)
以及[首次发送指南](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/f43b9b1432edb6f5e5a5962078ab4ccb4593d7bd/docs/evidence/serve-compute-selectors-20261221/guide.csv)。
9,150 条观测来自离线及实机，需分看 `declaration`、`observed_access` 和 `sources`。
`newer_*` 指向后续证据，使用新能力前核对实际部署。

`read_after_loss.sdk_access` 是 SDK 提供的 GET 业务入口。使用同版 SDK 和
`read_after_loss.target` 再查 `GET`，在 `contract.observed_access` 中核对该 GET
所有记录的实际访问方式。上例 Evals 的业务入口为 `resource`，配对读取实际使用 `sdk_get`。
`paired_observations` 汇总各入口的相关读取，`total_get_observations` 也包含该 GET 的其他用途。
如需了解当前状态，用原客户端显式读取一次。

* 丢失确认后，`read_after_loss` 只列能显式查询**当前状态**的 GET。beta 删除须保留
  `?beta=true`，读到 404 也不能确认哪次操作生效。取消后查同一任务并核对状态拼写。
  搜索活动无法重建结果页，再搜可能延长保留期。空值表示本指南没有提供对应建议。
  结果未知时保留未决操作，不依据查询自动重发。
* **首次发送前**，在同一份工具仓源码按 `first_send.direct_first_send` 选取 Python 同步、
  异步或 Node 入口之一。19 个单次方法和 beta 删除合计 20 个方法。压缩与计数的
  `beta` 和多代理头选项（`multi_agent` 或 `multiAgent`）分别设置。删除使用原完整目标。
  已发送的操作沿用原客户端。
* 真实客户端使用对应 SDK。Python 的类型化压缩和程序读取器使用 Pydantic 2。
  Node 使用支持 JSON 原文上下文的 22 或更新版。[MIT 客户端源码](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/7aaa9a1450f8281b60909e5c55ad9f5fecb13fb6/tools)
  中的 Python 读取器会在首次创建请求副本时固定 SDK 适配器暴露的默认请求头。
  一次操作内保持租户、项目和传输不变。原始回放留在引擎仓。

## Batch 结果与 Evals

从可信检出的仓库根目录执行 `sha256sum -c batch-evals.sha256`，核对许可和 17 份源码后再导入。
从源码安装这些模块。共用的 `write_client` 文件也随工具续答和项目标题包分发。
Python 使用 3.11 或更新版本、Pydantic 2 和 OpenAI SDK，
Node 使用 22 或更新版本及对应 SDK。参见[已验证版本和检查项](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/445546faedf9783c286b8d0be704cd6955ead91b/docs/evidence/serve-client-dependencies-20261228/clients.json)。

* 在 `tools/serve_responses/batch_results` 中调用 `read_batch_results` 或
  `readBatchResults`，传入原请求、作业 ID、输入原文、可信的输入和文件摘要、下载字节上限。
  所有下载与结果行核验通过后才能交付索引。返回的工具调用仅作数据处理。
* 在 `tools/serve_responses/eval_client` 中用 `checked_eval_reads(client)` 读取 Python SDK
  资源，Node 使用 `readEvalResource` 和 `iterEvalPages`。翻页期间保持原客户端打开。
  写入失联后先确认 `evals.write_receipts`，再把含 `/v1` 的完整原目标、原请求和原键交给
  `recover_eval_write`、`recover_eval_write_async` 或 `recoverEvalWrite`。
  查回失败时停止并对账，不可通过重发创建来确认结果。

合成示例见 [Python](tests/direct/test_jobs.py) 和 [Node](tests/direct/test_jobs.mjs)。
引入 Batch 与 Evals 之前的四套归档可用[原工具仓提交](https://github.com/thomas-hiddenpeak/qwen4-thor-tools/tree/a3deb78f2f8267d0f9c20cf7c2f3610ecd827062)还原。
旧 Batch、Evals 操作若从[此前的引擎源码](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/7a1b33fb4bc299d78965b74cf8f14854dd73e0c8/tools/serve_responses)
发起，仍使用该版并保持共享请求头不变。

## Chat 和 Responses 客户端

本仓可独立构建四种客户端归档。单轮读取包与[引擎交接记录](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/cee4f73a81785fafe28133eb706360c304293c21/docs/evidence/serve-poll-recovery-20261228/README.md)
一致。服务端可脱离这些应用客户端运行。请从可信、干净的 Git 检出开始，浅克隆也可使用。
在 Linux 上打包需要 Python 3.11 或更新版本、支持 `archive --mtime` 的 Git 和 GNU gzip。
无需引擎仓、模型、运行中的服务或已安装的 OpenAI SDK。

| 包 | 选择方式 | 文件数 | SHA-256 前缀 |
|---|---|---:|---|
| 单轮 Chat 与 Responses 读取器 | 默认 | 8 | `1840fc20adff` |
| Responses 工具续答和写入恢复 | `--tool-followup` | 10 | `b739ae8e07c1` |
| 以上两组加项目标题与引用校验 | `--project-title` | 16 | `f951bce1f65f` |
| 可恢复的两轮发行记录查询 | `--release-lookup` | 14 | `2f47a14b398c` |

普通及 beta Responses 输入页须等 `read_response_input_page`、其异步版本或
`readResponseInputPage` 返回完整页再保存游标。包含 `write_client` 的两包
核对可见的调用 ID 和程序父 ID，限 1 至 256 个 UTF-8 字节。计算机调用 ID 限
1 至 128 个英文字母、数字、短横线或下划线。服务端搜索的 ID 必须为 `null`，
客户端搜索须有非空 ID。保留函数结果省略目标的形式。会话归档沿用自身限制。
失败时保留原游标，核对原件后再读取。单页不能确认跨页关联。

SDK 的 JSON 查回抛出 `ResponsePending` 时，保存响应 ID。下次读取、显式取消或续流时将已校验的通知传给 `pending`。
保留原租户、选择器、请求体和工具记录。只保存 ID 无法核对先前看到的模型、创建时间和输出上限。
取消中断时，先按已知 ID 查回再做决定。

按[轮询示例](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/7aaa9a1450f8281b60909e5c55ad9f5fecb13fb6/docs/SDK_METHOD_COMPATIBILITY.md#从后台轮询恢复同一条响应)使用本地密钥和操作范围存取 `q4t_rp1` 断点。
将最近一次可信断点与工具执行日志一起保存。该记录不含 SSE 位置。
在 Python 和 Node 之间接续时保留原始 JSON。将数字取整可能导致回执校验失败。
[前一版](https://github.com/thomas-hiddenpeak/qwen4-thor-tools/tree/82acfb5e127a138f350c57f1336c2d7910165edf)可恢复 `q4t_rc6` 流式断点，无法打开 `q4t_rp1`。在途操作保留签发版本。

Responses 读取器会保存服务实际给出的 `max_output_tokens`。即使原请求省略它或传 `null`，
恢复时仍须保持该值。进度消息可以暂时省略，完整终态不能改写或丢失已知上限。
发生冲突时，保留最后可信断点和已执行记录，停止交付工具。不要将实际取值写回原请求。
已看到上限的读取器使用 `q4t_rc6`。只保留数字位置或旧格式断点时，无法推断此前的上限。
[引入输出上限检查之前的版本](https://github.com/thomas-hiddenpeak/qwen4-thor-tools/tree/bae8d9e84b71f2eaf7dd7be13a6affd20425c161)无法打开新格式，旧任务继续保留原版本。
缺少先前记录时，仅凭一次 JSON 查询无法判断服务选定的上限是否变化。
同一 ID 的补查通过校验后可首次记录上限，流位置不变。未通过校验的补查不改断点。

Responses 读取器在交付工具、返回后台轮询状态和推进游标前核对用量。
`tool_usage` 只出现在回包中。若提供该报告，搜索次数和图像用量要分别核对。
完整回放应与原终态一致。缺少报告时用量未知，不能通过搜索动作数推算账单。
核对工具用量前的[历史版本](https://github.com/thomas-hiddenpeak/qwen4-thor-tools/tree/4e235834a3dfdb3b0b47ab2ed151dce685b052fc)支持 `q4t_rc5`，但不核对托管工具用量，轮询前也可能漏检模型用量。

Responses 读取器会在交付工具或推进游标前核对 `input_transformations` 的可见来源、顺序和前后一致性。
不要将这个仅输出字段写回创建请求。MCP 审批决定会开启新一轮。活跃 `wait_agent` 接收的子消息保持在本轮。
排队和执行中的 JSON 回包在交出轮询 ID 前也须匹配原历史。保留完整模板、引用原件和已知历史以核对来源。只有前序 ID 时无法重建完整历史。rev798 和旧队列可能没有该字段。
前台 JSON 创建后可从头按 SSE 查回。中断后沿用已核对的游标。后台仅在创建时指定 `stream=true` 才能按 SSE 查回，其他后台任务用 JSON。
保留原始请求和键。新读取器支持旧断点。未见实际输出上限时，核对 `current_turn` 完整快照或观察到省略记录时签发 `q4t_rc5`，
[引入该断点前的版本](https://github.com/thomas-hiddenpeak/qwen4-thor-tools/tree/ce0a36975a4bdda2fdf4df189e8729ec77506764)不能打开它。在途操作请保留签发版本。

Responses 读取器在交付工具或查回前校验原始 `background_options`。保存完整的请求、键和断点。
`2h` 和 `8h` 要求后台、标准处理和非流式。关联标识不引用对话历史。
仅在服务支持该字段时提交。rev798 还不支持。仅对使用[此历史版本](https://github.com/thomas-hiddenpeak/qwen4-thor-tools/tree/2b6b2e8aa74288f4236af211ec721a6f44cff243)的操作保留该版本及其状态。

十文件包不含 Chat 辅助模块。已存 Chat 操作请选择包含 Chat 辅助模块的包。
使用完整归档并保留原始相对路径。包内包含 Python 模块、Node ES 模块和 Responses 的
TypeScript 类型声明。接入实际 SDK 时参阅[本版恢复规则](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/cee4f73a81785fafe28133eb706360c304293c21/docs/evidence/serve-poll-recovery-20261228/README.md#在途操作与回退)。

```sh
python3 -IB tools/client_handoff.py --build
python3 -IB tools/client_handoff.py --tool-followup --build
python3 -IB tools/client_handoff.py --project-title --build
python3 -IB tools/client_handoff.py --release-lookup --build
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
单轮读取包与[原始源码](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/7aaa9a1450f8281b60909e5c55ad9f5fecb13fb6/tools)逐字节相同。
核验工具沿用[引擎打包逻辑](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/cee4f73a81785fafe28133eb706360c304293c21/tools/ci/client_handoff.py)。
保留 [MIT 许可](LICENSE) 和源码中的 Unicode 声明。后续更新时成组替换匹配的源码和回执。
已有操作沿用签发包、原请求与断点。按需从[此前提交](https://github.com/thomas-hiddenpeak/qwen4-thor-tools/tree/1ab1bbb6b32937f6650bbf9e52857e194510ab84)
恢复上一版工具续答与项目标题包。对照签发记录核实摘要，旧客户端需要人工核对调用 ID。不能为修复安装而重发写入。

### 恢复两轮发行记录查询

新建的自动 Responses 查询使用 `responses-release-v7`。Chat 查询沿用 `chat-release-v5`。
Responses 请完整保留私有目录，包括 `poll-key` 和随进度
生成的 `call-poll-history`、`answer-poll-history`。接续时会在读取项目记录或交付答案前
核对对应回合已经观察到的信息。检查失败请保留现场，核对最新可信副本，不要重新生成密钥
或重发请求。离线复核凭据时不会修复中断的写入。本地无法识别整个目录一起回滚。

旧任务保持原有保护范围。前版读端不能打开 v7，在途任务请保留签发它的版本。
手动流程不变。详见 [Thor 恢复复核](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/543453c6026473198faccc15336b8656d78f06b4/docs/evidence/serve-lookup-pending-20261228/README.md)。

**新操作**可选 `--release-lookup`。包内提供 Chat 和 Responses 读取器与项目查询客户端。
应用数据、通用任务管理、另包的写入和标题助手均不在其中。
客户机使用 Linux 和 Python 3.11 或更新版本。Node 客户端经私有管道启动包内的
Python 收据程序，服务端无需运行该程序。

1. 核实归档，解包至新的私有应用目录，核对文件。两次核对均使用同一检出和
   `--release-lookup`。解包后的绝对路径须保持不变。
2. 另取已核准的公开 `issued.json`，按应用目录内的相对路径
   `docs/evidence/<name>/issued.json` 存放。固定该路径和可信交接记录中的 SHA-256。
   `<name>` 须匹配 `[A-Za-z0-9_-]+`，摘要须为 64 位小写十六进制。
   保留原始字节。读取器要求第 4 至 6 行依次为 publication 开头、PASS 状态和版本号。
   回答对应这份记录。如需确认服务当前状态，请另行检查。
3. 从解包根目录运行应用，准备私有父目录 `.q4t-work/` 或 `build/`。在其下选择未占用的操作路径，
   由客户端创建操作目录。参考 [Python 和 Node 示例](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/7aaa9a1450f8281b60909e5c55ad9f5fecb13fb6/docs/APPLICATION_SERVICE.md#客户端与恢复边界)
   配置匹配的 SDK 和服务的创建回执能力。两个查询类位于
   `tools/examples/response_project_receipt.py` 与 `tools/examples/js/response_project_receipt.mjs`。

只调用一次 `start`。中断后用原目录、原身份、原记录、SDK 设置、beta 选择和回答格式调用
`resume`。需要远端恢复时传入能力声明，省略时只检查本地凭据。
结果不明时保留整个目录，先与服务对账。禁止重建操作或从其他检出迁入在途任务。
本包应从原工具仓提交还原同一归档，应用数据须另行保管。

四个查询与读取模块和 [clients.json](clients.json) 中的上游提交一致。
`tools/project_tasks/` 下的两个文件只保留所需的私有文件操作、锁与两种错误码。
清单另存两份上游文件裁剪前的摘要。

新建 Responses 操作请保留完整原请求。函数或自定义工具结果中的图片和文件必须各有一个有效来源。
仅有被隐藏的 URL 无法识别图片。读取器在派发、查回、取消和续读前拒绝无效结果，工具文本原样保留。
同样检查引用、前序响应、会话、封存前文和返回的结果。提交截图时要有来源，历史截图的地址可能已隐藏。
流中出现来源冲突，或已完成的工具结果缺少 `output` 时，客户端保留最后确认的断点，停止补查。
标记为 `in_progress` 的 `added` 通知仍允许补查。客户端会对照已见事件核对查回结果，拒绝内容变化。

请保留完整请求和对应提示版本。提示展开后，本轮用户直接输入至少两张图片时开启自动压缩。
引用的历史和工具结果中的图片不计入。即使原设置不全，已知本轮有两张直接输入的图片时，完成回包也须保留具体开关。
读取器会核对已生效的图像策略，并将已确认的开关
写入 `q4t_rc4`、`q4t_rc5` 或 `q4t_rc6` 断点，恢复时继续核对。旧读取器无法打开这种断点。

Responses 的续流与完整重放 GET 会传递原请求中显式指定的
`stream_options.include_obfuscation`。省略时沿用服务默认填充。该选项只用于 `stream: true`，
不能混用 Chat 的 `include_usage`。保留原始 JSON，核对种子、超时和成对的取消字段，日志中不要写入取消值。

需要朗读时将 `q4t_audio` 设为 `{"format":"pcm16","voice":"Ryan"}`。
Python 可放在 `extra_body`，Node 放在请求体。声音还可用只含 `id` 的对象，访问权限由服务检查。
仅需文本时省略此项。显式 `null` 非法。保留原始请求，发现语音合同错误时不要派发工具或重发创建。
断点续流只能核实收到的部分。要核实全部录音，请从原响应 ID 完整重放。
待完成的回包不能含语音回执。续读的 PCM 按 Base64 四字符边界匹配。
开始朗读后不能追加正文。即使取消，也要核对已见转录和保留的正文。

沿用[未含语音检查的旧包](https://github.com/thomas-hiddenpeak/qwen4-thor-tools/blob/6a73593abeea3ca2616de82ff7e024fa52c90b4d/clients.json)时，应用须自行核对语音选项、音频事件归属、PCM 边界和转录。
未决操作保留签发客户端、原键和断点。

## 项目查询、日志对账与文件分页

这些客户端按工具仓源码交付。使用可信的固定提交，保持检出路径稳定。
上文四份归档各有独立清单。Linux 上的 Chat 和日志对账使用 Python 3.11 或更新版本即可。
文件分页使用应用提供的 OpenAI SDK。导入时不会安装引擎或下载 SDK。

### 离线检查 Chat 操作日志

前两条命令只显示在线客户端的选项，不发请求。将 `run` 设为其中一个客户端创建的私有日志目录。
最后一条命令只读检查，不发送请求、不执行工具、不重放。

```sh
python3 -IB tools/examples/agent_tools_demo.py --help
python3 -IB tools/examples/project_query.py --help
python3 -IB tools/examples/tool_recovery.py --directory "$run"
```

命令正常退出时也要看 JSON 的 `state`。已保存最终回复仍须业务核对。
写入者还在运行时先等待。结果未知时保留整个目录，向原应用对账，自动重试始终关闭。
需要保存私有细节时，用 `--output` 指定 `.q4t-work/` 下、日志目录外的新文件。
旧操作保留原客户端、原路径和数据，不跨检出搬迁。已存两轮发行记录查询使用上文专用查询包恢复。

### 查询核准的项目资料

两个在线命令都接收 `--base-url` 和 `.q4t-work/` 下未占用的 `--directory`。
使用独立的私有检出，只放入核准的输入。应用数据与日志不要提交到 Git。
在专用克隆中先将 `/docs/` 加入 `.git/info/exclude` 再放入本地资料。
确认 Git 未跟踪这些输入，只逐件暂存源码。
演示程序使用固定样例。项目客户端另需 `--question`，可读取相对检出根目录的
`docs/` 下的 Markdown、JSON 或 `build/q4t.release.json`。
问题和命中的资料片段可能发给所选服务。按引用的行号和来源摘要核对答案。
[Node 项目参数校验器](tools/examples/js/project_profile.mjs)只检查参数格式和大小。
每个来源的访问授权与有界读取由应用负责。

命令行只适用于获准使用且允许无凭据请求的本机服务。
项目查询需要鉴权时，通过 `client=` 给 `tools.examples.project_query.run`
传入已配置的 `ChatClient`，使用与它一致的服务地址。不要把凭据写入参数或 URL。
Thor 开发实测全程持有[引擎 GPU 租约](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/main/AGENTS.md)。
这些命令均不启动服务。

### 用 Node SDK 查询项目资料

新建多轮 Chat 查询时，从完整工具仓源码运行[查询命令](tools/serve_protocol/query_project.py)。
Node 子进程只负责一次 SDK 请求，Python 管理日志、核对原始回包及整批工具参数后才读取获准资料。
[两轮发行记录查询](#恢复两轮发行记录查询)有独立入口，已有四个归档均不变。

使用 Linux、Python 3.11 及以上和支持 JSON 原始数字文本的 Node.js 22 及以上版本。
`sdk` 指向可信的 OpenAI 包目录（如 `/app/node_modules/openai`）或包含该依赖的项目根目录（`/app`）。
默认使用 7.47.0，使用 6.34.0 时显式加 `--sdk-version 6.34.0`。不会自动下载 SDK。
遵循上文的资料和访问规则，将 `base` 设为获准使用的本机服务地址，每次新查询使用新的日志路径。

```sh
run=.q4t-work/first-node-query
python3 -IB tools/serve_protocol/query_project.py --help
python3 -IB tools/serve_protocol/query_project.py \
  --sdk-directory "$sdk" --base-url "$base" --directory "$run" \
  --question 'Read docs/release.md and cite the lines giving the release number.'
python3 -IB tools/examples/tool_recovery.py --directory "$run"
```

默认使用流式响应，JSON 模式加 `--no-stream`。指定 `--protocol-sha256` 后要求协议摘要完全匹配，
省略时仍由两端核对声明的协议和能力。需要鉴权时，使用 `api_key=` 和按需提供的 `ca_file=`
构造 `tools.serve_protocol.js_client.JsSdkClient`。调用 `tools.examples.project_query.run` 时，
通过 `client=` 传入该客户端，地址用 `client.base_url`。不要在命令行、问题或 URL 中提供凭据。

资料缺失是一项工具结果。请求中断时，即使此前的工具结果已经持久保存，后续请求的结果也可能未知。
等写入方停止后离线检查原目录。不能只因没有收到终态就重发请求或重跑工具。使用答案前逐项核对引用和来源摘要。

改编自[采用 MIT 许可的引擎桥接和测试夹具](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/1376674513d5ca0f551d30a4dc91206e5d3e9f9a/tools/serve_protocol)。
[离线测试](tests/test_node_project.py)默认使用内存模拟。若要使用已安装的 SDK，将 `Q4T_PROJECT_TEST_SDK`
和 `Q4T_PROJECT_TEST_VERSION` 分别设为包目录和精确版本，再运行
`python3 -IB -m unittest discover -v -s tests -p test_node_project.py`。

### 读取 Files 分页与转换旧函数声明

| 任务 | Python | Node |
|---|---|---|
| 读取核验过的 Files 分页 | [files_client.py](tools/serve_responses/files_client.py) 的 `iter_file_pages` 或 `iter_file_pages_async` | [files_client.mjs](tools/serve_responses/files_client.mjs) 的 `iterFilePages` |
| 显式转换 Chat 请求 | [legacy_tools.py](tools/examples/legacy_tools.py) 的 `migrate_legacy_functions` | [legacy_tools.mjs](tools/examples/js/legacy_tools.mjs) 的 `migrateLegacyFunctions` |

使用 Node.js 22 或更新版本。文件时间戳核对需读取 JSON 数字原文，
旧函数转换用 `JSON.rawJSON` 保留精确数字。
使用没有隐式过滤条件的专用 SDK 客户端。接受整页后再保存 `last_id`，遇到 `has_more=false` 即停止。
中断后将 `after` 设为已确认的最后一个游标，保持身份、排序和用途不变。
仅确认文件列表页面内存预留失败时才缩小被拒页面，最多缩小五次。
Chat 转换保留对话历史，不修改原请求，不发送请求。

本组模块、用例与旧函数合成夹具源自 [MIT 许可的引擎源码 d19bdabb8](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/d19bdabb869be1f67c48c84fb5efa25a18f8e591)。
三个 Python 命令在隔离模式下从本检出导入模块。Files 和旧函数转换助手与原件逐字节相同。

## 缓存分组与视觉查询

新任务使用工具仓的完整源码。这五个文件改编自 [MIT 许可的引擎示例](https://github.com/thomas-hiddenpeak/qwen4-thor/tree/b0fe3e2355d64f2fb0e1f89a025fb53d4ca27b47/tools/examples)，独立于四个归档。
在 Linux 上用 Python 3.11 或更新版本，从工具仓根目录执行。已有操作与数据留在原检出。
新缓存状态增加了每路词元序列的摘要。

### 离线准备代理分组

将 `MODEL_DIR` 设为可信的 Qwen3.8-Flash-Next 本地分词器目录。在客户端环境安装 Transformers，
本次使用 5.17.0。为每组使用新的私有目录。准备阶段只读本地分词文件，不加载权重或发送请求。

```sh
python3 -IB tools/examples/agent_cache_demo.py prepare \
  --model-dir "$MODEL_DIR" --boundary 8192 --directory .q4t-work/group
```

使用 `--boundary 32768` 另建目录。执行以下命令会**实际发送 5 条生成请求**。
先在可信服务上配置[配套缓存与槽位容量](https://github.com/thomas-hiddenpeak/qwen4-thor/blob/b0fe3e2355d64f2fb0e1f89a025fb53d4ca27b47/docs/AGENT_CACHE_INTEGRATION.md)，将 `BASE_URL` 设为其源地址。示例使用无需 API Key 的直连入口。

```sh
python3 -IB tools/examples/agent_cache_demo.py run \
  --directory .q4t-work/group --base-url "$BASE_URL"
```

客户端重新核对提示原文、词元、共享前缀和容量。主会话先写入缓存，三个子会话并发请求，再将三份结果回填到主会话。
原始文本完整保留，包括以 `length` 截断的内容。请核对终止原因和实际缓存命中量。
每条流须匹配原请求，包含用量、`[DONE]` 并读到 EOF。目录包含取消凭据、会话和响应，须保持私有。
中断后保留 `run-started.json`，对照服务记录和本地请求、响应确认结果，不得重发整组来恢复。

### 查询启用视觉的服务

以下命令会**发送媒体**，仅输入获准的文件。PNG、JPEG 只需标准库。使用 TLS 时指定 HTTPS 源地址，
按需用 `--ca-file` 提供私有 CA、用 `--api-key-file` 传入密钥文件。密钥须为当前用户所有的普通文件，
权限设为 0600，最多 4096 字节。客户端检查已打开的文件，无需安装网关。

```sh
python3 -IB tools/examples/vision_query.py --base-url "$BASE_URL" \
  --image "$IMAGE" --question 'Read the table.'
python3 -IB tools/examples/vision_query.py --base-url "$BASE_URL" \
  --video "$VIDEO" --frames 8 --question 'Which way does the object move?' \
  --schema-file tools/examples/vision_direction.schema.json --max-tokens 768
```

客户端检查媒体能力、展开后的预检、输入用量和完整回答，默认 SSE，`--no-stream` 选择 JSON。
输出预算默认 256 个词元，不自动重试。schema 同时进入提示与输出约束，视觉准确性须另验。

本地视频需要同一 Python 环境提供带 FFmpeg 的 OpenCV，本次使用 4.8.0。
CPU 子进程从最多 128 MiB 的普通文件采样 2 至 32 帧，检查时间戳递增，默认限时 30 秒。
显式实验接口 `sample_video(..., backend="jetson")` 另需 Pillow、PyGObject 与 Jetson GStreamer 组件。
硬件解码仍待验收，查询命令固定使用 CPU 采样。在引擎设备开发时遵守[独占租约规则](CONTRIBUTING.md)。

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
