# Yuan Q8 多 NUMA 推理网关

在目标 Linux ARM64 主机解压后，执行 **`bash n2.sh serve`**。默认探测全部可用 NUMA 节点，每个节点启动一个独立常驻进程，自动绑定 CPU 与内存。网关统一监听 `127.0.0.1:8080`。无需手填核号或执行 numactl。

## 启动和检查

将压缩包与同名 .sha256 放入 /storage/tmp。为保留旧服务配置，请在新目录解压。需要 Python 3.9+、Bash、sha256sum、SVE2、I8MM、FP16。程序、Q8 权重、词表和验证数据均在包内。

~~~bash
cd /storage/tmp
sha256sum -c yuan-n2-q8-1024-gateway.tar.gz.sha256
tar -xzf yuan-n2-q8-1024-gateway.tar.gz
cd yuan-n2-q8-1024-gateway
bash n2.sh serve
~~~

进程前台常驻，Ctrl+C 或 SIGTERM 停止。另开终端查询状态并发起请求。以下例子使用 curl，也可直接用已有 HTTP 客户端。

~~~bash
curl -sS http://127.0.0.1:8080/health
curl -sS http://127.0.0.1:8080/metrics
curl -sS http://127.0.0.1:8080/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"Yuan-embedding-2.0-zh","input":["什么是液冷？","数据中心可以使用液体带走热量。"],"dimensions":1024}'
~~~

`bash n2.sh topology` 只显示计划。启动后以 `/health` 的实际核验为准。单节点与多节点使用同一条启动命令。也可以限定使用部分节点，或按需改变监听地址。

~~~bash
bash n2.sh serve --nodes 0,1 --port 8090
bash n2.sh serve --nodes 0 --threads 2 --workers 8
bash n2.sh serve --host 0.0.0.0 --port 8080
~~~

以上命令任选一条。服务使用 HTTP/1.1，无内置鉴权或 TLS。默认只监听本机。跨机器访问时，请按实际部署限制可访问的网络范围。

### 工作目录

启动脚本、调优、离线分词、接口测试和编译统一优先使用 `/storage/tmp/yuan-n2-<UID>`。如果存储卷未挂载或没有权限，会尝试程序目录下的 `.yuan-work`。两者均不可用时，程序报错退出。启动脚本会覆盖继承的 `TMPDIR`、`TMP` 和 `TEMP`，禁止将工作目录指定到 `/tmp` 或其子目录，包括经符号链接解析后指向这些位置的路径。

自定义时，例如 `YUAN_WORKDIR=/storage/tmp/yuan-prod bash n2.sh serve`，请指定当前用户拥有、其他用户和组不可写的独立目录。显式指定无效目录将报错。调优日志与结果压缩包保存在工作目录中，选出的 `best-nodeN.json` 保留在程序目录。HTTP 缓存仅驻留内存。

## 如何核对绑定

1. 从 Linux 各 node 的 cpulist 和 meminfo、进程 CPU affinity、Mems_allowed_list 求可用节点及核号。保留有可用 CPU 和内存的节点，支持核号不连续的情况。手动指定未获准的节点会报错。虚拟机必须向 guest 暴露相应拓扑。
2. 每节点进程在读取权重前设置 MPOL_BIND，调用 get_mempolicy 核验内存策略和节点掩码。主线程绑定该节点的首个选中 CPU。权重读入独立匿名内存，各实例各持一份约 333 MB 的权重，另需计算工作区。每个计算线程绑定单独的 CPU，子线程继承内存策略。
3. 网关通过 /proc 检查线程亲和性，并在启动时抽样各实例匿名页分布。查看 `cpus`、`thread_masks_verified`、`memory_policy` 和 `anonymous_pages`。例如节点 1 的大部分页应在键 `"1"` 下。若内核未开放 numa_maps，页数为 null，策略回读和线程检查仍必做。可读时本地页不足 95% 则初始启动失败。分页快照为启动时采集。虚拟 NUMA 和宿主机实际物理放置需分别判断。
4. 任一配置节点初始绑定或加载失败，会退出并报错。运行中若子进程退出或推理超时，健康进程继续服务，未完成条目最多重试一次，故障进程自动重建。`ready` 表示至少一个可用，`all_ready` 表示所有实例均可用。`/health` 在全部不可用时返回 503。

## 输入和输出

`POST /v1/embeddings` 支持 input 为单个字符串、字符串数组、单个 ID 数组或多个 ID 数组。原始文本截取前 510 个正文 token，再加 101、102。直接传 ID 需包含这两个特殊符号，总长度 2 至 512，不要添加 padding。输出按输入顺序排列，`data[i].index` 从 0 开始。每条输出为官方投影的前 1024 维重新 L2 归一化。

`encoding_format` 默认 float，也支持 base64。后者每项为小端 FP32 的 4096 字节经 Base64 编码，可减少 JSON 数字转换开销。`usage.prompt_tokens` 统计本次请求的输入总 token 数，包含重复项和缓存命中。请求请提供 Content-Length，不支持 chunked。`GET /v1/models` 返回支持的模型名。请求超限、队列已满、引擎不可用、推理等待超时分别返回 413、429、503、504。

## 吞吐和缓存

| 参数 | 默认 | 含义 |
|---|---:|---|
| `--nodes` | auto | 全部可用节点，也可用 0,2 或 0-1 |
| `--workers` / `--threads` | 自动 | 每节点并发组数、每组线程数。无调优文件的 16 核节点默认 8×2 |
| `--pv` | 自动 | 8、15、16 三种注意力实现。无配置时选 8，15 带概率残差补偿 |
| `--batch-ms` | 2 | 轻载时收集短文本的最长额外等待，满长直接调度。繁忙时排队时间另计 |
| `--max-batch` | 16 | 单个计算批最多条数，另有合计 512 对齐 token 限制，设为 1 可对照 |
| `--cache-mib` / `--token-cache-mib` | 128 / 8 | 全网关共享的向量和分词缓存预算，按条目估算，分别设为 0 可关闭 |
| `--cache-ttl` | 3600 | 缓存有效秒数，LRU 淘汰，过期后查找时失效。设为 0 禁用两级缓存 |
| `--max-items` / `--max-body` | 256 / 2097152 | 单次输入条数和 HTTP 请求体字节上限，每条文本最多 65536 字符 |
| `--max-pending` / `--clients` | 4096 / 256 | 排队与在算的唯一条目总数上限、HTTP 连接数上限 |
| `--timeout` / `--engine-timeout` | 180 / 60 | 请求等待推理秒数、单个计算批的超时秒数 |

按文本条目轮转各请求。分发时优先使用空闲比例高、在算 token 较少的节点，负载相同时轮转。计算较快的实例能更早接下一批。短文本按 8-token 面板打包，共享 QKV、注意力输出和 FFN 的线性计算。每条分别重置位置编码、分开执行双向注意力、有效长度池化与投影。满长文本占一个完整面板组，大数组可跨所有实例并行。无需等一个 HTTP 大请求全部完成再接下一个请求。

相同输入在同一个请求内、跨并发请求和跨节点共享计算结果。缓存使用标准化后的 token 序列作键，文字分词缓存用文字摘要作键。缓存和进程内正在计算的条目分开管理。即使关闭缓存，同时到达的相同输入仍只会计算一次。缓存不写磁盘，重启清空。观察 `/metrics` 的 `computed_items`、`joined`、`cache_hits`、`cross_request_batches`、`batch_sizes`、`queue_items` 和各实例的 `busy`、`metrics.items`。空计数可能不显示。

## 验证和调优

建议在空闲服务器上、正式服务启动前运行。测试使用独立回环端口，自行启动和停止引擎，不会向运行中的服务发请求。

~~~bash
bash n2.sh topology
bash n2.sh api-test
bash n2.sh api-bench 2>&1 | tee api-bench.log
~~~

`api-test` 包括独立测试子进程的故障恢复演练。`api-bench` 关闭两级缓存，预热后交替测数组与并发单条，逐字节比较向量，并报告每秒处理的文本条数。最后单独报告热缓存耗时。满长语料直接用 token ID，短文本包含分词。两者都使用 HTTP 和 Base64 输出。比较数组与单条时请看 items_s，HTTP 请求数的含义不同。

已有单节点调优结果时，将相应的 best-node0.json、best-node1.json 等放在本目录，重启服务即可自动读取匹配配置。所有节点使用同一二进制、同一 PV 精度，避免缓存内容随节点变化。配置不一致时默认优先 SVE I8MM，PV 回到 8。`--no-tuning` 忽略已有文件。单节点调优和离线编码的命令见 [README](./README.md)。

`--local-shards 2` 只供在无 NUMA 的 ARM 平板上验证，按 CPU 掩码分成两组，不设置内存策略，不会自动进入此模式。服务器正常启动既不需要也不应使用该参数。
