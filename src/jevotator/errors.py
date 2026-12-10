"""Custom exceptions for jevotator."""


class JevotatorError(Exception):
    """Base error for all jevotator errors."""


class QuestionParseError(JevotatorError):
    """Raised when a question DSL file cannot be parsed."""


class MissingParameterError(JevotatorError):
    """Raised when a required template parameter is missing."""


class TriggerParseError(JevotatorError):
    """Raised when a branch trigger expression cannot be parsed."""


class BatteryValidationError(JevotatorError):
    """Raised when a battery YAML definition fails validation."""


class BackendError(JevotatorError):
    """Raised when an annotator backend fails."""


class BudgetExceededError(JevotatorError):
    """Raised when estimated or actual spend exceeds max_usd."""
