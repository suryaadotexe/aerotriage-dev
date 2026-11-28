"""AI assessment pipeline package (Gemini multimodal + optional Roboflow)."""

from ai.assessment_pipeline import (
    EvidenceCombinationOutcome,
    PipelineRunResult,
    assess_media,
    combine_gemini_and_roboflow,
    submit_human_verification,
)
from ai.gemini_client import (
    GeminiAPIError,
    GeminiAssessmentPayload,
    GeminiAuthError,
    GeminiClient,
    GeminiClientError,
    GeminiConfigurationError,
    GeminiConnectivityStatus,
    GeminiRateLimitError,
    GeminiTimeoutError,
    GeminiUnsupportedModelError,
    GeminiValidationError,
)
from ai.prompts import SYSTEM_INSTRUCTION, build_assessment_prompt
from ai.roboflow_client import RoboflowAssessmentResult, RoboflowClient

__all__ = [
    "EvidenceCombinationOutcome",
    "GeminiAPIError",
    "GeminiAssessmentPayload",
    "GeminiAuthError",
    "GeminiClient",
    "GeminiClientError",
    "GeminiConfigurationError",
    "GeminiConnectivityStatus",
    "GeminiRateLimitError",
    "GeminiTimeoutError",
    "GeminiUnsupportedModelError",
    "GeminiValidationError",
    "PipelineRunResult",
    "RoboflowAssessmentResult",
    "RoboflowClient",
    "SYSTEM_INSTRUCTION",
    "assess_media",
    "build_assessment_prompt",
    "combine_gemini_and_roboflow",
    "submit_human_verification",
]
