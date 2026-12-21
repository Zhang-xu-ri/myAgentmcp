from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from myagent.domain import TaskMode


TASK_ANALYSIS_PROTOCOL = "myagent-task-analysis-v1"


# Keep the Task Analyzer's checklist actionable.  A dimension name alone tells
# the model what to mention, but not what question must be answered or what
# evidence is sufficient to close it.  These contracts are deterministic and
# intentionally describe investigation obligations, not repository facts.
_INVESTIGATION_CONTRACTS = {
    "references": {
        "question": "Which symbols reference or depend on the task anchor?",
        "evidence": ("find_references", "task_slice"),
        "omission_risk": "A caller or consumer can remain unmodified.",
    },
    "forward_execution_path": {
        "question": "What executable relationships happen downstream of the entry point?",
        "evidence": ("find_relationships:outgoing", "task_slice:outgoing"),
        "omission_risk": "The patch can stop before the observable side effect.",
    },
    "upstream_callers": {
        "question": "Which callers or entry points reach the changed symbol?",
        "evidence": ("find_relationships:incoming", "task_slice:incoming"),
        "omission_risk": "A second entry path can keep the defect alive.",
    },
    "tests": {
        "question": "Which tests exercise the relevant symbol or execution path?",
        "evidence": ("find_tests", "search:tests"),
        "omission_risk": "Verification can cover only a nearby unit and miss the path.",
    },
    "alternative_implementations": {
        "question": "Are there implementations, subclasses, or overrides with the same contract?",
        "evidence": ("find_relationships:both", "search:implementations"),
        "omission_risk": "Only one implementation can be fixed while another remains broken.",
    },
    "exception_paths": {
        "question": "Where are failures raised, translated, or handled?",
        "evidence": ("find_relationships:both", "search:exceptions"),
        "omission_risk": "The success path can pass while the real failure path remains wrong.",
    },
    "async_paths": {
        "question": "Which deferred, event, queue, or async boundaries carry this behavior?",
        "evidence": ("find_relationships:both", "search:async"),
        "omission_risk": "A delayed consumer can observe stale or incomplete state.",
    },
    "state_reads_writes": {
        "question": "Where is the relevant state read and written?",
        "evidence": ("find_relationships:both", "search:state"),
        "omission_risk": "The write can be correct while a reader still exposes the old state.",
    },
    "persistence": {
        "question": "Which database or persistence operations participate in the behavior?",
        "evidence": ("find_relationships:both", "search:persistence"),
        "omission_risk": "An in-memory fix can be lost at commit or reload.",
    },
    "cache": {
        "question": "Which cache reads, writes, or invalidations affect the result?",
        "evidence": ("find_relationships:both", "search:cache"),
        "omission_risk": "The source of truth can change while a stale cache remains visible.",
    },
    "config": {
        "question": "Which configuration or environment values change the execution path?",
        "evidence": ("find_relationships:both", "search:config"),
        "omission_risk": "The fix can work only under one deployment configuration.",
    },
    "frontend_api": {
        "question": "How does the user-facing client connect to the API or backend handler?",
        "evidence": ("find_relationships:both", "search:api"),
        "omission_risk": "Backend tests can pass while the actual UI request remains broken.",
    },
    "dependencies": {
        "question": "Which direct imports or package boundaries constrain the change?",
        "evidence": ("find_dependencies", "search:dependencies"),
        "omission_risk": "The change can violate an ownership or dependency boundary.",
    },
    "git_history": {
        "question": "What recent history explains the regression or intended invariant?",
        "evidence": ("git_history",),
        "omission_risk": "A repair can revert an intentional compatibility decision.",
    },
}


@dataclass(frozen=True)
class TaskClassification:
    task_type: str
    mode: TaskMode
    risk: str
    needs_review: bool
    needs_graph: bool
    reasons: tuple[str, ...]
    # These fields make the deterministic task analysis a first-class input to
    # investigation.  They are additive so older callers that only inspect the
    # original routing fields remain compatible.
    signals: tuple[str, ...] = ()
    required_dimensions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["protocol"] = TASK_ANALYSIS_PROTOCOL
        result["mode"] = self.mode.value
        result["investigation_contract"] = IntentRouter.investigation_contract(
            self.required_dimensions
        )
        return result


class IntentRouter:
    DEEP_HINTS = (
        "refactor",
        "refactoring",
        "rewrite",
        "architecture",
        "migrate",
        "migration",
        "cross-module",
        "across modules",
        "重构",
        "重写",
        "架构",
        "迁移",
        "跨模块",
        "全局",
    )
    FAST_HINTS = (
        "typo",
        "spelling",
        "comment",
        "comments",
        "readme",
        "rename label",
        "错别字",
        "拼写",
        "注释",
        "文案",
    )
    HIGH_RISK_HINTS = (
        "delete",
        "remove data",
        "migration",
        "database",
        "auth",
        "authentication",
        "token",
        "permission",
        "security",
        "payment",
        "删除",
        "清空",
        "数据库",
        "权限",
        "认证",
        "支付",
        "安全",
    )
    # Symptoms often describe the observed failure without using the words
    # "bug", "fix", or "error". Keep these deliberately specific so that a
    # feature request to add a pending state is not mistaken for a bugfix.
    BUG_SYMPTOM_PATTERNS = (
        # Issue trackers often describe defects without the word "bug". Keep
        # these patterns tied to failure/regression language so ordinary
        # feature requests are not promoted into the exhaustive bug checklist.
        r"\b(?:investigate|diagnose|reproduce|trace)\b.{0,120}\bissue\s*#?\d+\b",
        r"\bissue\s*#?\d+\b.{0,120}\b(?:regression|crash|panic|failure|wrong\s+result)\b",
        r"\b(?:regression|crash|panic|segmentation\s+fault|debug\s+failure|internalerror)\b",
        r"\b(?:wrong|incorrect|invalid)\s+(?:result|output|code|behavior|behaviour)\b",
        r"\b(?:duplicate|duplicated)\s+(?:metadata|field|entry|result)\b",
        r"\bstill\s+(?:shows?\s+|remains?\s+|is\s+)?pending\b",
        r"\b(?:remains?|stays?|left)\s+pending\b",
        r"\b(?:does\s+not|doesn't|not|never)\s+(?:update|refresh|reload)\b",
        r"\b(?:fails?|failed)\s+to\s+(?:update|refresh|reload)\b",
        r"\b(?:stale|out[- ]of[- ]date|inconsistent)\s+(?:state|status|data)?\b",
        r"\bintermittently\b",
        r"仍然\s*(?:是|处于|显示为)?\s*pending",
        r"仍未(?:更新|刷新|改变)",
        r"还是\s*(?:错误|pending|旧状态)",
        r"有时(?:不更新|不刷新|失败|失效)",
        r"(?:状态|数据)(?:不一致|异常|不正确)",
        r"点击后(?:没有|未|无法)(?:刷新|更新)",
        r"成功(?:后|但).{0,20}(?:仍然|仍是|仍处于|仍显示|还是|依旧|却).{0,20}(?:pending|失败|错误|旧)",
    )

    def classify(self, prompt: str) -> TaskClassification:
        lowered = prompt.lower()
        reasons: list[str] = []
        signals: list[str] = []
        if self._contains_any_term(lowered, self.DEEP_HINTS):
            mode = TaskMode.DEEP
            reasons.append("prompt contains a cross-module or structural-change signal")
        elif len(prompt) <= 120 and self._contains_any_term(lowered, self.FAST_HINTS):
            mode = TaskMode.FAST
            reasons.append("prompt is short and contains a low-scope editing signal")
        else:
            mode = TaskMode.BOUNDED
            reasons.append("defaulted to bounded mode")

        high_risk = self._contains_any_term(lowered, self.HIGH_RISK_HINTS)
        risk = "high" if high_risk else ("medium" if mode != TaskMode.FAST else "low")
        if high_risk:
            signals.append("high_risk")
            reasons.append("prompt contains a high-risk subsystem or operation signal")
            if mode == TaskMode.FAST:
                mode = TaskMode.BOUNDED
                reasons.append("high risk promoted fast mode to bounded")

        task_type = self._task_type(lowered)
        if task_type not in signals:
            signals.append(task_type)
        required_dimensions = self._required_dimensions(task_type, mode, lowered)
        # The relationship graph is the default for any non-trivial task, not
        # only for tasks that happen to contain a deep-mode hint.  A bounded
        # bugfix or behavior trace still needs callers, state, tests, and
        # cross-layer edges before an implementation can be grounded.  Keep
        # the fast path for genuinely small documentation edits only.
        needs_graph = mode == TaskMode.DEEP or (
            mode != TaskMode.FAST and task_type != "documentation"
        )
        return TaskClassification(
            task_type=task_type,
            mode=mode,
            risk=risk,
            needs_review=mode != TaskMode.FAST or risk != "low",
            needs_graph=needs_graph,
            reasons=tuple(reasons),
            signals=tuple(signals),
            required_dimensions=required_dimensions,
        )

    def analyze(self, prompt: str) -> dict[str, object]:
        """Return the stable, machine-readable Task Analyzer contract.

        The classifier remains the single source of routing truth. This
        wrapper adds the original task and explicit pending duties so CLI and
        benchmark consumers can audit why a relationship investigation is
        required before any model call.
        """
        task = str(prompt).strip()
        classification = self.classify(task)
        result = classification.to_dict()
        result["task"] = task
        result["checklist"] = [
            {
                "dimension": dimension,
                "required": True,
                "status": "pending",
                "source": "task_semantics",
            }
            for dimension in classification.required_dimensions
        ]
        result["investigation_contract"] = self.investigation_contract(
            classification.required_dimensions
        )
        result["next_stage"] = "task_relationship_graph"
        return result

    @staticmethod
    def investigation_contract(
        dimensions: tuple[str, ...] | list[str] | set[str],
    ) -> list[dict[str, object]]:
        """Return stable investigation obligations for the selected duties.

        The returned objects are copies so callers can persist or annotate
        them without mutating the process-wide contract definitions.
        """
        result: list[dict[str, object]] = []
        ordered_dimensions = sorted(dimensions) if isinstance(dimensions, set) else dimensions
        for dimension in ordered_dimensions:
            name = str(dimension).strip()
            contract = _INVESTIGATION_CONTRACTS.get(name)
            if contract is None:
                # Unknown dimensions can be introduced by a future router or
                # repository-derived graph. Keep them visible instead of
                # silently dropping a required duty.
                result.append(
                    {
                        "dimension": name,
                        "question": f"What repository evidence closes the {name} duty?",
                        "evidence": [],
                        "omission_risk": "The required investigation duty remains unbounded.",
                    }
                )
                continue
            result.append(
                {
                    "dimension": name,
                    "question": contract["question"],
                    "evidence": list(contract["evidence"]),
                    "omission_risk": contract["omission_risk"],
                }
            )
        return result

    @staticmethod
    def _task_type(prompt: str) -> str:
        # Low-scope documentation wording commonly contains "fix" (for
        # example "fix a README typo"). Classify that explicit surface before
        # the generic bug verb so strict bug duties do not expand a text edit
        # into state/database/cache investigation.
        if IntentRouter._contains_any_term(
            prompt, ("readme", "documentation", "文档")
        ):
            return "documentation"
        if IntentRouter._contains_any_term(
            prompt,
            (
                "bug",
                "bugs",
                "bugfix",
                "bugfixes",
                "fix",
                "fixes",
                "fixed",
                "fixing",
                "修复",
                "错误",
            ),
        ):
            return "bugfix"
        if IntentRouter._has_bug_symptom(prompt):
            return "bugfix"
        if IntentRouter._contains_any_term(
            prompt, ("refactor", "refactored", "refactoring", "重构")
        ):
            return "refactor"
        if IntentRouter._contains_any_term(
            prompt, ("test", "tests", "tested", "testing", "测试")
        ):
            return "test"
        if IntentRouter._contains_any_term(prompt, ("doc", "docs")):
            return "documentation"
        if IntentRouter._contains_any_term(prompt, ("config", "configuration", "配置")):
            return "configuration"
        if IntentRouter._contains_any_term(
            prompt,
            (
                "trace",
                "flow",
                "execution path",
                "call chain",
                "behavior",
                "行为",
                "链路",
                "调用链",
                "执行路径",
            ),
        ):
            return "behavior"
        return "feature"

    @staticmethod
    def _contains_any_term(prompt: str, terms: tuple[str, ...]) -> bool:
        """Match task vocabulary without ASCII substring collisions."""
        for term in terms:
            if not term:
                continue
            if any("\u4e00" <= char <= "\u9fff" for char in term):
                if term in prompt:
                    return True
                continue
            pattern = rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])"
            if re.search(pattern, prompt, flags=re.IGNORECASE):
                return True
        return False

    @staticmethod
    def _has_bug_symptom(prompt: str) -> bool:
        return any(
            re.search(pattern, prompt, flags=re.IGNORECASE | re.DOTALL)
            is not None
            for pattern in IntentRouter.BUG_SYMPTOM_PATTERNS
        )

    @staticmethod
    def _required_dimensions(
        task_type: str, mode: TaskMode, prompt: str
    ) -> tuple[str, ...]:
        """Return deterministic investigation duties implied by task semantics.

        The Exploration Controller still adds repository-derived and keyword
        dimensions.  This small semantic layer prevents a bug/refactor/trace
        task from depending on whether the model happened to use one of the
        exact words in a later search query.
        """
        required: set[str] = set()
        if mode in {TaskMode.BOUNDED, TaskMode.DEEP}:
            required.update(
                ("references", "forward_execution_path", "upstream_callers", "tests")
            )
        if mode == TaskMode.DEEP:
            required.update(("dependencies", "alternative_implementations", "git_history"))
        if task_type == "bugfix":
            # A bug task must explicitly inspect every relationship family that
            # commonly creates a partial fix. Repositories without one of these
            # paths can satisfy the duty with evidence-backed NOT_APPLICABLE;
            # absence of a keyword in the prompt is not evidence of absence.
            required.update(
                (
                    "alternative_implementations",
                    "async_paths",
                    "cache",
                    "exception_paths",
                    "frontend_api",
                    "persistence",
                    "state_reads_writes",
                )
            )
        elif task_type == "refactor":
            required.update(("dependencies", "alternative_implementations"))
        elif task_type == "configuration":
            required.add("config")
        elif task_type == "behavior":
            required.update(("forward_execution_path", "upstream_callers"))
        # A task that explicitly names an async/event concern must inspect it
        # even when the phrase is not one of the router's task-type labels.
        if IntentRouter._contains_any_term(
            prompt,
            ("async", "asynchronous", "await", "event", "queue", "异步", "事件", "队列"),
        ):
            required.add("async_paths")
        return tuple(sorted(required))
