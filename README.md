# zAgent · MyAgent MCP

**公开 Beta · Python 3.11+ · MCP stdio**

在已有项目中，先找实现、调用者和必须保留的行为，再动手改代码。
zAgent 提供本地源码证据和可选验证工具，推理和编辑由你使用的编程助手负责。
仓库名是 `zAgent`，安装包和终端命令沿用 `myagent-mcp`。

## 安装

从 [GitHub Releases](https://github.com/Zhang-xu-ri/zAgent/releases) 下载 `.whl`，在下载目录打开终端。Windows CMD：

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install myagent_mcp-0.1.700b1-py3-none-any.whl
myagent-mcp --version
```

也可以在已激活的虚拟环境中从 Git 安装同一版本：

```text
python -m pip install "git+https://github.com/Zhang-xu-ri/zAgent.git@v0.1.700b1"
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

在客户端中说：“先调用 `investigate_change_packet`，帮我找新增结算折扣的实现位置、现有计算逻辑和可能受影响的调用方，先不修改。”例如：

```json
{"requirement":"新增结算折扣，保留原有退款规则"}
```

| 场景 | 工具与读法 |
| --- | --- |
| 只有业务需求 | `investigate_change_packet` 传 `requirement`。先读 `before_edit`，用 `source_id` 查 `sources` 的文件和行号。 |
| 已知目标 | 同一工具改传 `changed_paths` 和 `changed_symbols`，可加 `response_detail: "focus"`。不要与 `requirement` 混用。 |
| 想知道函数如何工作 | `source_question` 传 `question`，可附 `path` 和 `symbol`。区分源码片段与模型生成的解释。 |
| 需要图查询 | 运行 `myagent-mcp index --workspace <项目路径>`，再用 `check` 查看状态。索引过期或不完整时，部分查询会拒答。 |

## 边界与安全

- 自然语言定位以 Python 为主，部分前端请求支持关联到 TypeScript/Vue。默认最多扫描 400 个源文件、共 6 MB，单文件上限 256 KB。`ambiguous` 表示仍有多个候选，`partial` 表示证据受限。静态匹配不等于运行时调用，也不是完整影响清单。
- 服务可能在工作区创建 `.agent` 数据目录。工具返回的源码可能由客户端发送给模型服务，只接入你有权分享的项目。
- 阅读测试不等于通过测试。仅在可信项目中授权执行验证，检查命令和测试可以运行项目代码。通过指定检查不代表没有其他回归。
- 这是试用版本，尚未证明能在所有项目中提高首稿正确率或减少耗时。

## 反馈与开发

遇到问题请在 [Issues](https://github.com/Zhang-xu-ri/zAgent/issues) 中提供版本、系统、语言、脱敏后的最小示例和预期结果。不要提交密钥或私有源码。
本仓库附带核心导航和接入回归测试。开发环境中运行 `python -m pip install -e . pytest`，按需安装解析器后运行 `python -m pytest -q`。
