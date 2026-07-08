import json
import re

from pydantic import BaseModel, Field

from core.exceptions import OutputParsingError
from core.logger import get_logger

logger = get_logger(__name__)


class ActionItem(BaseModel):
    task: str
    owner: str = "Unassigned"
    due_date: str | None = None


class MeetingExtraction(BaseModel):
    key_topics: list[str] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


class MeetingOutput(BaseModel):
    summary: str
    extraction: MeetingExtraction
    language_code: str
    language_name: str


def _strip_json_fences(text: str) -> str:
    text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text.strip())
    return text.strip()


def parse_extraction(raw_response: str) -> MeetingExtraction:
    cleaned = _strip_json_fences(raw_response)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError:
                raise OutputParsingError(
                    f"Could not parse JSON from LLM response.\nRaw: {raw_response[:300]}"
                ) from exc
        else:
            raise OutputParsingError(
                f"LLM response contained no JSON object.\nRaw: {raw_response[:300]}"
            ) from exc

    try:
        result = MeetingExtraction.model_validate(data)
    except Exception as exc:
        raise OutputParsingError(
            f"JSON parsed but failed schema validation: {exc}\nData: {data}"
        ) from exc

    logger.info(
        "Extraction parsed: %d topics, %d decisions, %d action items, %d questions",
        len(result.key_topics),
        len(result.decisions),
        len(result.action_items),
        len(result.open_questions),
    )
    return result
