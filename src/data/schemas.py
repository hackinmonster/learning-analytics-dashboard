"""Pydantic schemas for data validation."""

from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field, field_validator


class ActionRecord(BaseModel):
    """Schema for a single student-problem interaction record."""
    
    skill: str = Field(..., description="Knowledge component being practiced")
    problemId: int = Field(..., description="Unique problem identifier")
    userId: int = Field(..., description="Unique student identifier")
    assignmentId: int = Field(..., description="Teacher-assigned problem set/activity")
    assistmentId: int = Field(..., description="Problem template from ASSISTments")
    startTime: float = Field(..., description="Start timestamp (Unix epoch)")
    endTime: float = Field(..., description="End timestamp (Unix epoch)")
    timeTaken: float = Field(..., ge=0, description="Time taken in seconds")
    correct: int = Field(..., ge=0, le=1, description="Right/wrong binary (0 or 1)")
    original: int = Field(..., ge=0, le=1, description="Correct with/without hints binary")
    hint: int = Field(..., ge=0, le=1, description="Hint requested on attempt binary")
    hintCount: int = Field(..., ge=0, description="Number of hints used on problem")
    hintTotal: int = Field(..., ge=0, description="Number of hints available for problem")
    scaffold: int = Field(..., ge=0, le=1, description="Problem is scaffolded binary")
    bottomHint: int = Field(..., ge=0, le=1, description="Final hint used binary")
    attemptCount: int = Field(..., ge=1, description="Attempt number on this problem")
    problemType: str = Field(..., description="Problem category")
    
    @field_validator('endTime')
    @classmethod
    def validate_timestamps(cls, v, info):
        """Ensure endTime is after startTime."""
        if 'startTime' in info.data and v < info.data['startTime']:
            raise ValueError("endTime must be >= startTime")
        return v
    
    @field_validator('hintCount')
    @classmethod
    def validate_hint_count(cls, v, info):
        """Ensure hintCount doesn't exceed hintTotal."""
        if 'hintTotal' in info.data and v > info.data['hintTotal']:
            raise ValueError("hintCount cannot exceed hintTotal")
        return v
    
    @field_validator('hint')
    @classmethod
    def validate_hint_logic(cls, v, info):
        """Ensure hint flag is consistent with hintCount."""
        if 'hintCount' in info.data:
            if v == 1 and info.data['hintCount'] == 0:
                raise ValueError("hint=1 but hintCount=0")
            if v == 0 and info.data['hintCount'] > 0:
                pass
        return v
    
    def to_datetime(self) -> tuple[datetime, datetime]:
        """Convert Unix timestamps to datetime objects."""
        return (
            datetime.fromtimestamp(self.startTime),
            datetime.fromtimestamp(self.endTime)
        )


class DataQualityReport(BaseModel):
    """Report on data quality metrics."""
    
    total_records: int
    valid_records: int
    invalid_records: int
    missing_values: dict[str, int]
    duplicate_records: int
    invalid_sequences: int
    timestamp_errors: int
    hint_logic_errors: int
    unique_users: int
    unique_skills: int
    unique_problems: int
    date_range: tuple[datetime, datetime]
