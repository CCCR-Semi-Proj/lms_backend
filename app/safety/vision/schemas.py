from datetime import datetime
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints, model_validator

ClientSeatState = Literal["present", "absent", "camera_error"]
BoardState = Literal["active", "away", "camera_error", "inference_error", "disconnected"]
NonemptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, pattern=r"^[^\x00]+$")]


class VisionMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    exam_session_id: NonemptyText
    source: Literal["inference", "exam_ui"]
    type: Literal["state_change", "heartbeat"]
    state: ClientSeatState | None = None
    stateSince: AwareDatetime | None = None
    modelVersion: NonemptyText | None = None
    fps: Annotated[FiniteFloat, Field(ge=0)] | None = None
    lastInferenceAt: AwareDatetime | None = None
    sentAt: AwareDatetime | None = None
    confidence: Annotated[FiniteFloat, Field(ge=0, le=1)] | None = None

    @model_validator(mode="after")
    def require_inference_state(self):
        if self.source == "inference" and (self.state is None or self.sentAt is None):
            raise ValueError("Inference events require state and sentAt")
        return self


class VisionEventReceipt(BaseModel):
    accepted: bool


class VisionCandidate(BaseModel):
    exam_session_id: str
    userId: str
    learnerName: str
    state: BoardState
    stateLabel: str
    lastHeartbeatAt: datetime
    lastInferenceAt: datetime
    modelVersion: str
    fps: float
    confidence: float | None = None


class VisionAlarm(BaseModel):
    threshold: int
    triggered: bool
    channel: str


class VisionCourseBoard(BaseModel):
    courseId: str
    courseTitle: str
    candidates: list[VisionCandidate]
    counts: dict[BoardState, int]
    alarm: VisionAlarm


class VisionBoardEvent(BaseModel):
    id: str
    exam_session_id: str
    learnerName: str
    courseId: str
    from_state: BoardState | None = Field(alias="from")
    to: BoardState
    createdAt: datetime


class EdgeModelStat(BaseModel):
    version: str
    precision: Literal["FP32", "INT8"]
    fileSizeMb: float
    latencyMs: float
    fps: float
    memoryMb: float
    precisionMetric: float
    recall: float
    missedSeated: int
    activeClients: int


class VisionBoard(BaseModel):
    generatedAt: datetime
    refreshSec: int
    courses: list[VisionCourseBoard]
    events: list[VisionBoardEvent]
    models: list[EdgeModelStat]
