"""Configuration owned by the visual GUI plugin."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class GuiSubagentConfig(BaseModel):
    """Screenshot/PyAutoGUI GUI execution with controlled text-slot input."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    max_steps: int | None = Field(default=None, ge=1, exclude=True)
    fail_on_max_steps: bool = Field(default=False, exclude=True)
    atomic_actions: bool = Field(default=True, exclude=True)
    coordinate_type: Literal["absolute", "relative", "qwen25"] = Field(default="absolute", exclude=True)
    screen_size: tuple[int, int] | None = Field(default=None, exclude=True)
    max_history_length: int | None = Field(default=None, ge=1, exclude=True)
    history_type: str = Field(default="thought_history", exclude=True)
    history_slide_chunk: int = Field(default=10, ge=1, exclude=True)
    num_max_images: int = Field(default=8, ge=1, exclude=True)
    num_compact_images: int | None = Field(default=3, ge=1, exclude=True)
    tool_result_max_chars: int | None = Field(default=None, ge=1, exclude=True)

    @model_validator(mode="after")
    def validate_kimi_compatibility(self):
        if not self.history_type.strip():
            raise ValueError("history_type must be non-empty")
        if self.screen_size is not None and any(size < 1 for size in self.screen_size):
            raise ValueError("screen_size dimensions must be positive")
        if self.num_compact_images is not None and self.num_compact_images >= self.num_max_images:
            raise ValueError("num_compact_images must be smaller than num_max_images")
        return self
