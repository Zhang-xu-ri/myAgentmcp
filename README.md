# MyAgent MCP

**让 AI 改代码前找对位置，改完后拿出验证结果。**

把 MyAgent MCP 接到 Claude Code、Codex 或其他支持 MCP 的编程助手。用一句业务需求开始，即使不知道文件名，也能让助手在本地项目里查找实现、比较已有做法、追踪受影响的调用方。每条源码线索都能回到具体文件和行号。

[下载公开 Beta](https://github.com/Zhang-xu-ri/myAgentmcp/releases/tag/v0.1.700b1) · [快速安装](#安装) · [接入客户端](#接入客户端) · Python 3.11+ · MCP stdio

## 一句需求，先弄清楚哪里该改、哪里不能动

> 给会员加九折优惠，保留原有退款规则。先告诉我应该改哪里，为什么？

搜索“折扣”可能同时找到展示价格的页面、接收请求的接口和计算金额的函数。真正要判断的是：**谁算出了最终金额，还有谁在用这个结果？**

| 开发时的问题 | MyAgent MCP 能提供的证据 |
| --- | --- |
| 应该从哪里改？ | 并列展示候选入口，区分接口、计算逻辑和数据写入。遇到重名或歧义，继续查关联调用，不强选一个答案。 |
| 项目里有没有现成做法？ | 找到相似实现、公共方法、参数约束和测试示例，把可复用的参考与修改目标分开。 |
| 改这里会影响谁？ | 沿调用关系查上游使用方、下游依赖和共享字段的其他写入位置，列出需要复查的代码。 |
| 补全代码要遵循什么约定？ | 把函数签名、调用实参、返回值用法和关联断言交给模型，让它按现有项目接口补全。 |
| 改完真的能用吗？ | 经授权后运行指定测试、类型检查或行为对照。分清哪些检查通过了，哪些行为还没有验证。 |

适合接手老项目、排查跨文件 Bug，以及在已有业务上加功能。自然语言定位以 Python 为主，也能关联部分 TypeScript/Vue 请求。**只想先看代码？** 需求定位无需预先建立完整索引，也不需要执行项目测试。

## 安装

从 [GitHub Releases](https://github.com/Zhang-xu-ri/myAgentmcp/releases) 下载 `.whl`，在下载目录打开终端。Windows CMD：

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install myagent_mcp-0.1.700b1-py3-none-any.whl
myagent-mcp --version
```

如果已经下载并解压源码，也可以在虚拟环境中进入含 `pyproject.toml` 的目录，直接安装：

```text
python -m pip install .
```

需要额外语言解析器时，运行 `myagent-mcp install-parsers`（需要网络）。
建议使用独立环境，避免和旧版 `myagent` 或其他项目的 Python 依赖冲突。

## 接入客户端

将下例的 `D:\projects\demo` 换成**待分析项目**的绝对路径。按所用客户端选择一条命令：

```cmd
myagent-mcp client-config --client codex --workspace "D:\projects\demo"
myagent-mcp client-config --client claude --workspace "D:\projects\demo"
```

命令只输出配置，把对应内容合并到客户端的 MCP 配置后重新加载。保留虚拟环境，配置会引用其中的 Python。
其他 stdio 客户端可以使用 `myagent-mcp serve --workspace "D:\projects\demo"`。这是等待客户端连接的服务，不是聊天窗口。

## 第一次使用

接入后，直接在编程助手里描述你的需求，让助手选择合适的工具。你不需要记工具名，也不用手写参数。

> 请用 MyAgent MCP 帮我分析：会员结算打九折，但原来的退款规则不能变。先别改代码。折扣应该加在哪里？有哪些现成逻辑可以复用？改完要跑哪些测试？请给出文件和行号，查不到的地方单独说明。

上面的配置命令在 Codex 和 Claude Code 中都将 MCP 服务命名为 `myagent`。如果配置了多个服务，想明确指定这一个，可以说“请使用 `myagent` 这个 MCP 服务”。如果你改过服务名，请用自己配置的名称。

<details>
<summary>开发者参考：直接调用工具时使用的参数</summary>

例如，向 `investigate_change_packet` 传入：

```json
{"requirement":"会员结算打九折，保留原有退款规则"}
```

| 场景 | 工具与读法 |
| --- | --- |
| 只有业务需求 | `investigate_change_packet` 传 `requirement`。先读 `before_edit`，用 `source_id` 查 `sources` 的文件和行号。 |
| 已知目标 | 同一工具改传 `changed_paths` 和 `changed_symbols`，可加 `response_detail: "focus"`。不要与 `requirement` 混用。 |
| 想知道函数如何工作 | `source_question` 传 `question`，可附 `path` 和 `symbol`。区分源码片段与模型生成的解释。 |
| 需要图查询 | 运行 `myagent-mcp index --workspace <项目路径>`，再用 `check` 查看状态。索引过期或不完整时，部分查询会拒答。 |

</details>

## 边界与安全

- 自然语言定位以 Python 为主，部分前端请求支持关联到 TypeScript/Vue。默认最多扫描 400 个源文件、共 6 MB，单文件上限 256 KB。`ambiguous` 表示仍有多个候选，`partial` 表示证据受限。静态匹配不等于运行时调用，也不是完整影响清单。
- 服务可能在工作区创建 `.agent` 数据目录。工具返回的源码可能由客户端发送给模型服务，只接入你有权分享的项目。
- 阅读测试不等于通过测试。仅在可信项目中授权执行验证，检查命令和测试可以运行项目代码。通过指定检查不代表没有其他回归。
- 这是试用版本，尚未证明能在所有项目中提高首稿正确率或减少耗时。

## 反馈与开发

遇到问题请在 [Issues](https://github.com/Zhang-xu-ri/myAgentmcp/issues) 中提供版本、系统、语言、脱敏后的最小示例和预期结果。不要提交密钥或私有源码。
本仓库附带核心导航和接入回归测试。开发环境中运行 `python -m pip install -e . pytest`，按需安装解析器后运行 `python -m pytest -q`。
