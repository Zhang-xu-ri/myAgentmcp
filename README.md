# MyAgent MCP

**让 AI 改代码前找对位置，改完后拿出验证结果。**

把 MyAgent MCP 接到 Claude Code、Codex 或其他支持 MCP 的编程助手。用一句业务需求开始，即使不知道文件名，也能让助手在本地项目里查找实现、比较已有做法、追踪受影响的调用方。每条源码线索都能回到具体文件和行号。

[下载公开 Beta](https://github.com/Zhang-xu-ri/myAgentmcp/releases/tag/v0.1.700b3) · [快速安装](#安装) · [接入客户端](#接入客户端) · Python 3.11+ · MCP stdio

**Beta 3：接入就能查，不需要预建索引。** 例如：“用 MyAgent MCP 梳理文件上传流程，找出前后端入口、共用同一把锁的位置和任务创建点。标出哪些地方还没查全。” 没有可用索引时，符号和引用查询自动搜索源码；静态候选不等于已经确认的运行时调用。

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
python -m pip install --upgrade myagent_mcp-0.1.700b3-py3-none-any.whl
myagent-mcp --version
```

从旧版升级时，在客户端配置指向的同一个 Python 环境中运行上面的升级命令，确认版本为 `0.1.700b3` 后重启 MCP 服务。无需为了源码问答重建索引。**旧数据库不会自动迁移**，需要原任务、记忆或索引时请看下方数据库说明。

如果下载的是源码，Windows CMD 可以在解压目录运行 `scripts\install.cmd`，再用 `scripts\myagent-mcp.cmd --version` 确认安装。也可以在自己的虚拟环境中进入含 `pyproject.toml` 的目录直接安装：

```text
python -m pip install .
```

Python 源码分析使用内置 AST。安装依赖需要网络或本地缓存；需要额外语言解析器时再运行 `myagent-mcp install-parsers`。可选安装 `rg` 加速大仓内容检索，没有它时使用 Python 回退。
建议使用独立环境，避免和旧版 `myagent` 或其他项目的 Python 依赖冲突。

## 接入客户端

将下例的 `D:\projects\demo` 换成**待分析项目**的绝对路径。按所用客户端选择一条命令：

```cmd
myagent-mcp client-config --client codex --workspace "D:\projects\demo"
myagent-mcp client-config --client claude --workspace "D:\projects\demo"
```

命令只输出配置，把对应内容合并到客户端的 MCP 配置后重新加载。保留虚拟环境，配置会引用其中的 Python。
其他 stdio 客户端可以使用 `myagent-mcp serve --workspace "D:\projects\demo"`。这是等待客户端连接的服务，不是聊天窗口。

**Trae 等使用 JSON 配置的客户端**：Beta 3 默认不启动后台索引。请把下面两处路径换成实际安装位置和项目根目录；保存后重新加载客户端，在新会话中确认服务可用。

```json
{
  "mcpServers": {
    "myagent": {
      "command": "D:/tools/.venv/Scripts/myagent-mcp.exe",
      "args": ["serve", "--workspace", "D:/projects/demo"]
    }
  }
}
```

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
| 已知目标 | `requirement` 可搭配 `source_path`、`source_symbol`，例如 `{"requirement":"检查计费条件","source_path":"src/orders.py","source_symbol":"calculate_total"}`。仅调查已知改动时，可单独传 `changed_paths`、`changed_symbols`。 |
| 想知道函数如何工作 | `source_question` 传 `question`，可附 `path` 和 `symbol`。区分源码片段与模型生成的解释。 |
| 追踪完整流程 | `source_question` 直接问“管理端文件上传的完整流程，涉及哪些前后端入口、锁和任务？”读 `groups` 和 `sources`。前端路径后缀、Python 锁实参与任务构造候选不是运行时绑定。 |
| 修改前调查 | `investigate_change_packet(requirement="优化文件上传确认接口，不能影响已有导入流程。")` 一次返回定位、复用、影响、原有断言和调查缺口。先看 `before_edit`、`investigation.unresolved`，按 ID 从 `sources` 取证。`requires_confirmation` 需要另行核实；同名未绑定调用不计入直接测试。`discovery.hits` 为原始命中行，`has_more` 时传回 `next.arguments` 继续读行，不会自动扩大分析范围。`retention_limited` 或 `truncated_by` 表示有遗漏风险。 |
| 查目录和引用 | `find_symbols` 和 `find_references` 默认自动选择；无新鲜索引时查源码。目录结果查看 `observed_matches`、`returned`、`omitted_observed` 和 `scan_complete`；`has_more` 时原样传回 `next.arguments`。翻页只复核当页文件，源码变动后请重新查询。引用的 `candidates` 不等同于图引用。 |
| 需要图查询 | 终端运行 `myagent-mcp index --workspace <项目路径> --resume`，完成后重启服务，使用 `myagent-mcp check --workspace <项目路径>` 查看状态。仅缺超限文件时，`partial_ready` 允许查已覆盖的符号、引用、关系与影响；深度查询仍要求完整图。 |

</details>

## 边界与安全

- 大仓需求定位先做内容筛选，再读取高相关候选；时间、文件数和字节数都有限制。`ambiguous` 表示仍有多个候选，`partial` 表示证据受限。未命中不等于不存在，静态匹配不等于运行时调用。
- 可在待分析仓库根目录创建 UTF-8 `.myagentignore`，每行一个相对路径或模式，例如 `gateway/nginx/built/`、`*.min.js`。规则也会影响直接读取，只排除确认无须分析的文件。
- Beta 3 按工作区隔离数据库，默认在 Windows 的 `%LOCALAPPDATA%/myagent-mcp` 或 `$XDG_CACHE_HOME/myagent-mcp`（回退 `~/.cache/myagent-mcp`）。旧库不自动迁移；如需以前的任务、记忆和索引，在各命令中显式指定 `--database .agent/agent.db`。`serve --auto-index` 可选开启有预算的后台索引，旧参数 `--no-auto-index` 仍有效。`index`、`check`、`doctor` 是终端子命令，不是 MCP 工具。
- 工具返回的源码可能由客户端发送给模型服务，只接入你有权分享的项目。
- 阅读测试不等于通过测试。仅在可信项目中授权执行验证，检查命令和测试可以运行项目代码。通过指定检查不代表没有其他回归。
- 这是试用版本，尚未证明能在所有项目中提高首稿正确率或减少耗时。

## 反馈与开发

遇到问题请在 [Issues](https://github.com/Zhang-xu-ri/myAgentmcp/issues) 中提供版本、系统、语言、脱敏后的最小示例和预期结果。不要提交密钥或私有源码。
本仓库附带核心导航和接入回归测试。开发环境中运行 `python -m pip install -e . pytest`，按需安装解析器后运行 `python -m pytest -q`。
