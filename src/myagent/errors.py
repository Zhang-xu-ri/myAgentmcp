class AgentError(Exception):
    """Base error for user-facing runtime failures."""


class ConfigError(AgentError):
    pass


class PolicyError(AgentError):
    pass


class StateError(AgentError):
    pass


class StaleEvidenceError(PolicyError):
    pass


class SourceContextError(PolicyError):
    """A patch needs current source ranges that are absent from model context."""

    def __init__(self, required_reads: list[dict]) -> None:
        super().__init__("Patch source ranges are absent from the current model context; reread before editing")
        self.required_reads = required_reads


class PatchError(AgentError):
    pass


class UndoConflictError(AgentError):
    pass


class ProviderError(AgentError):
    pass

