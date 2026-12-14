# Yuan 中文向量推理引擎 · Neoverse N2

[下载完整离线包和校验文件](https://github.com/huanghaozi/yuan-embedding-n2/releases/tag/v1.0.0) · [Hugging Face Q8 权重](https://huggingface.co/huanghaozi/Yuan-embedding-2.0-zh-Q8-N2) · [部署及 API](./GATEWAY.md) · [上游模型](https://huggingface.co/IEITYuan/Yuan-embedding-2.0-zh)

为 Linux ARM64 上的中文检索提供 **1024 维、最长 512 token** 的向量推理。C++ 实现 W8A8 线性层、SVE2 / I8MM 内核和分块注意力。网关自动识别可用 NUMA 节点，每个节点加载一份权重，绑定计算线程和内存。单条并发请求与数组请求进入同一调度器，支持跨请求合批、重复输入合并、内存缓存和故障恢复。

目标机为每 NUMA 节点 16 核的 Neoverse N2。需要 128 位 SVE2、I8MM、FP16、Python 3.9+ 标准库、Bash 和 sha256sum。运行时可完全离线。启动目录应可写、可执行。

## 快速启动

将 Release 中的两个文件复制到服务器的 `/storage/tmp`，在空目录中解压。使用下列命令查看 CPU 和内存布局，然后在全部可用节点上启动服务。

~~~bash
cd /storage/tmp
sha256sum -c yuan-n2-q8-1024-gateway.tar.gz.sha256
tar -xzf yuan-n2-q8-1024-gateway.tar.gz
cd yuan-n2-q8-1024-gateway
bash n2.sh topology
bash n2.sh serve
~~~

另开一个终端检查启动时核验的绑定结果，并请求两个向量。默认端口仅监听本机。服务未内置鉴权。

~~~bash
curl -sS http://127.0.0.1:8080/health
curl -sS http://127.0.0.1:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"Yuan-embedding-2.0-zh","input":["图书馆周末开放吗？","本馆周六正常开放。"],"dimensions":1024}'
~~~

### 工作目录

启动脚本、调优、离线分词、接口测试和编译统一优先使用 `/storage/tmp/yuan-n2-<UID>`。如果存储卷未挂载或没有权限，会尝试程序目录下的 `.yuan-work`。两者均不可用时，程序报错退出。启动脚本会覆盖继承的 `TMPDIR`、`TMP` 和 `TEMP`，禁止将工作目录指定到 `/tmp` 或其子目录，包括经符号链接解析后指向这些位置的路径。

自定义时，例如 `YUAN_WORKDIR=/storage/tmp/yuan-prod bash n2.sh serve`，请指定当前用户拥有、其他用户和组不可写的独立目录。显式指定无效目录将报错。调优日志与结果压缩包保存在工作目录中，选出的 `best-nodeN.json` 保留在程序目录。HTTP 缓存仅驻留内存。

## 单节点满长吞吐与 API 测试

停止已运行的服务，在同一目录执行以下命令。单节点调优用 24 条不同的满长输入，以完成的向量数计时。HTTP 测试比较数组请求和并发单条的每秒向量数，单列缓存命中耗时。

~~~bash
bash n2.sh tune --node 0
bash n2.sh api-test
bash n2.sh api-bench --nodes 0
# 只在第一个节点启动服务
bash n2.sh serve --nodes 0
~~~

单独做数值检查可运行 `bash n2.sh check --node 0`。完整调优已包含检查。选择另一节点用 `--node 1`，两次分开测。CPU 和内存均绑定到指定节点，绑定失败会报错。`--local` 只供无 NUMA 的平板验证，不能用于服务器成绩。

结果目录下的 `summary.json` 按复测中位 RPS 降序列出入围配置。`trials.jsonl` 是每次测试，CSV 是每个请求的任务号、执行组和开始结束时间。`system.json` 记录 CPU 特征、可用 CPU、内核与 cgroup。若允许读子进程的 numa_maps，最终轮还会在启动约 2 秒后记录匿名内存页数，查看 `anonymous_pages`。这些是虚拟机内的观测，物理放置还受宿主机配置影响。调优会生成 `results-*.tar.gz` 和 `best-node0.json`。后续 encode 自动复用匹配节点的配置。重复调优更新该节点的最佳配置，旧结果目录仍保留。

~~~bash
# 每个 UTF-8 文本行对应一个请求，输出路径须尚不存在
bash n2.sh encode --node 0 --text pairs.txt --out pairs.f32
python3 quality.py short.fp32 pairs.f32 --pairs

# 如果已有 ID 文件，每行含 101 和 102，空格分隔，无 padding
bash n2.sh encode --node 0 --ids full.ids --out docs.f32
python3 quality.py full.fp32 docs.f32
~~~

所有相对路径按解压目录解释。输出为小端 FP32 原始数组，每行 1024 个浮点数，占 4096 字节，顺序与输入相同。读取可用 `numpy.fromfile('docs.f32', '<f4').reshape(-1, 1024)`。文本模式对每行使用随包 WordPiece 词表，截取前 510 个正文 token 后加 [CLS] 与 [SEP]，包括空行。程序不做滑窗切片，不支持手工 [PAD]。特殊 Unicode 或需要严格对齐时，可以用官方分词器先生成 ID 文件。

~~~bash
# 此步仅供另装了 tokenizers 的工作站使用
python3 prepare.py --text pairs.txt --ids new.ids
~~~

## 测试口径

* 公开测试集有 24 条不同的 512-token 合成中文长输入，覆盖图书馆、博物馆和植物园，另有 8 组短检索问答。该小样本只供回归和选参，建议在业务数据上另测检索质量。
* 1024 维指最后一层对所有有效 token 求均值，再取官方 1024→1792 带偏置投影矩阵的前 1024 行，最后做 L2 归一化。相似度用点积。文档库和查询需保持相同输出规范。原有 1792 维向量可截取前 1024 项再归一化，直接取池化层得到的旧向量需要重新编码。
* 计时覆盖已装载模型从 token ID 到归一化向量。每个执行组先预热一次，所有线程同时放行，从放行到最后一个请求完成计算总吞吐。包含分发、嵌入查表、全部 24 层、池化、输出投影和归一化。排除文件读写、建线程、分词、网络和排队。p50/p95 是单请求计算耗时。每次重复重新做全量前向，不缓存向量。`tok_s = 512 × rps`。
* 数值筛选用独立的 FP32 参考。自动选参要求长短两集合中每个向量余弦 ≥ 0.995、任意两条向量的相似度绝对误差 ≤ 0.02、短检索无参考命中丢失。此为本包使用的筛选标准，可在 quality.py 核对。调优不自动裁剪 FFN。
* 16 核筛选 16×1、8×2、4×4、2×8、1×16，前者为并发组数，后者为每组线程数。按允许 CPU 数自动缩减，`--cores` 指定上限。先按内核与注意力模式筛选，再对快的两组尝试 32/64/128 行分块和 K=512/1024 或不分块。取复筛前两项，并始终保留并发初筛第一名，共 2 到 3 项交替复测，每项默认 3 轮，每轮 24×4=96 个满长请求。可指定 `--rounds 5 --repeat 8` 增加样本。结果是已测组合中的最高中位数，不能保证全局最优。
* `yuan-n2` 使用 SVE 的整数矩阵指令，需要 svei8mm。`yuan-hybrid` 用 NEON I8MM 做矩阵乘法，保留 SVE2 窄化与 SVE 指数计算。虚拟机未暴露 svei8mm 时只跑后者。`yuan-arm` 是平板用 NEON I8MM 路径。入口脚本设置 SVE 向量长度 128 位，避免在宽向量机器上直接调用定宽二进制。

## 算法与精度选项

512 token 时每层的主要乘加为 `4×512×1024² + 2×512×1024×4096 + 2×512²×1024`。24 层约 167.50 GMAC，线性层占 92.31%，FFN 占 61.54%。保留全部层、全部 token、16 个双向注意力头和绝对位置编码。

1. 从原始 FP32 重新量化。对输入通道设置可逆对角缩放 S，计算 (X S⁻¹)(W S)ᵀ。尺度由激活统计与权重列峰值给出，离线将平均舍入偏差吸收到偏置。权重按输出通道对称 INT8，激活按 token 动态 INT8，累加 INT32。查词表用逐行 Q8，位置、归一化、偏置、末端投影保留 FP32。yuan.q8 是专用预排布，不能直接给 GGUF 工具使用。
2. 合并 Q/K/V 三个投影。Key 偏置对一行 logits 产生相同平移，可由 softmax 消去。8×8 微内核用 16 个向量累加器，内循环每 8 个 K 元素做 16 条 SMMLA，完成 512 次乘加。每个线程只为当前的 8 个查询保留分数，避免生成完整多头分数矩阵。
3. Q、K 按头和位置动态量化。SVE 路径用 FEXPA 加一阶残差，GELU 用 tanh 近似的等价 sigmoid 形式。`--pv 8` 将减去行最大值后的指数映射到 0…127，再按量化和重归一化。`--pv 15` 额外编码 128 倍的有符号舍入残差，两次整数矩阵乘法合并，可保留更多小概率。`--pv 16` 对概率乘 V 用 FP16 分段累加、FP32 合并。前两种 V 按头内列量化。
4. 并发组共享只读模型和任务队列，各自独立工作区。组内线程按 token 分片，在注意力处按头分配，前馈残差保持在线程本地。每个线程绑定一个 CPU。模型先绑定内存策略，再读入匿名缓冲，避免直接依赖跨节点文件映射。
5. 另有实验性 FFN 通道裁剪，按激活标准差与对应输出列范数乘积排序，并补偿省略通道的均值。底层可执行文件支持 `--ff 4096|3840|3584|3072|2560`。裁剪会损失精度，默认关闭。

## 样本验证

一加平板在 Linux ARM64 环境运行 NEON I8MM 版本，以两个 CPU 分组模拟两实例。默认 PV8 在长样本上的最小 FP32 对照余弦为 0.99870，短样本 8 个查询均命中对应文档。PV8、PV15 和 PV16 均通过上述阈值。平板无法验证实际 N2 内存放置和 SVE2 吞吐，请在目标机用 `tune`、`api-bench` 和 `/health` 确认。

## 从源码构建

仓库包含引擎、脚本、分词表与公开测试向量。已下载离线包时可直接运行。自行编译可在 Linux ARM64 上使用 GCC 14、静态运行库和 Python。将 [yuan.q8](https://huggingface.co/huanghaozi/Yuan-embedding-2.0-zh-Q8-N2/resolve/main/yuan.q8) 保存到仓库根目录，然后执行以下命令。

~~~bash
echo 'ea143522eb13382fac0b1a048656c4244241ff7b48941fa894ff448b4bdd8b15  yuan.q8' | sha256sum -c -
bash build.sh n2
bash build.sh hybrid
bash n2.sh check --node 0
~~~

还要打包时，运行 `bash build.sh tablet` 生成第三个二进制，然后用 Python 3.11+ 运行 `python3 package.py`。输出在 dist 目录。发布包内包含 SHA256SUMS，修改后需重新打包。实际推理无需 PyTorch。

## 用合成样本重新校准

以下命令在独立的源码副本中运行，依赖 Python 3.11+、NumPy、safetensors、PyTorch、Transformers 和 tokenizers。将原模型及 2_Dense 子目录下载到同一目录。脚本按类别选择各 8 条满长样本做测试，再各选 8 条做校准，生成 FP32 参考向量和统计量。

~~~bash
python3 fixtures.py
python3 prepare.py --model /path/to/Yuan-embedding-2.0-zh --corpus synthetic.jsonl
python3 pack.py /path/to/Yuan-embedding-2.0-zh --out recalibrated.q8
~~~

发布权重采用另一组校准统计。使用合成校准集重新量化时，权重及其哈希会变化。若要复现发布版推理结果，请使用上面提供的权重。

原始模型与词表来自 [IEITYuan/Yuan-embedding-2.0-zh](https://huggingface.co/IEITYuan/Yuan-embedding-2.0-zh)，按上游 [Apache-2.0 许可](./LICENSE-APACHE-2.0.txt) 分发。保留[原始模型卡](./MODEL_CARD.md)和[来源及校验信息](./SOURCE.txt)。本版对模型进行了量化、权重重排和输出投影截取。
